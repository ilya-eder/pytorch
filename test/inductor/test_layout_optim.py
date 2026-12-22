# Owner(s): ["module: inductor"]
import copy
import os
import random
import unittest

import torch
import torch.distributed as dist
from torch import nn
from torch._dynamo.utils import same
from torch._inductor import config
from torch._inductor.test_case import run_tests, TestCase
from torch.testing._internal.common_cuda import tf32_off
from torch.testing._internal.common_utils import skipIfXpu
from torch.testing._internal.inductor_utils import GPU_TYPE, HAS_GPU


USE_DDP_WRAPPER = os.environ.get("USE_DDP_WRAPPER", "1") == "1"
HAS_NCCL = dist.is_available() and dist.is_nccl_available()


class Model2Conv(nn.Module):
    def __init__(self, dim=512, manual_graph_break=False):
        super().__init__()
        self.conv1 = nn.Conv2d(3, dim, kernel_size=3, stride=2, bias=False)
        self.conv2 = nn.Conv2d(dim, dim, kernel_size=3, stride=2, bias=False)
        self.manual_graph_break = manual_graph_break

    def forward(self, x):
        x = self.conv1(x)
        if self.manual_graph_break:
            torch._dynamo.graph_break()
        x = self.conv2(x)
        return x

    def get_example_inputs(self):
        return (torch.rand(2, 3, 16, 16),)


@skipIfXpu(msg="ccl doesn't currently work on the XPU stack")
class TestLayoutOptim(TestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()

        # Only the DDP-wrapped tests need the process group.
        if not HAS_NCCL:
            return

        # not use a fixed port for stress test
        tot_retry = 5
        for retry_no in range(tot_retry):
            try:
                port = random.randint(10000, 60000)
                if GPU_TYPE == "cuda":
                    backend = "nccl"
                elif GPU_TYPE == "xpu":
                    backend = "ccl"
                dist.init_process_group(
                    backend=backend,
                    init_method=f"tcp://localhost:{port}",
                    world_size=1,
                    rank=0,
                )
                break
            except RuntimeError:
                if retry_no == tot_retry - 1:
                    raise
                else:
                    continue

    def verify_accuracy(
        self, model_class, use_ddp_wrapper=USE_DDP_WRAPPER, is_train=False
    ):
        # there are 2 potential ways to introduce graph breaks
        # 1. manually
        # 2. using DDP
        # if we are not using DDP to introduce graph breaks, do that manually
        def wrap_mod(m):
            if is_train:

                def f(*inp):
                    x = m(*inp)
                    x.sum().backward()

                    grads = []
                    for _, param in m.named_parameters():
                        grad = param.grad
                        if param.grad is None:
                            grad = torch.zeros_like(param)
                        grads.append(grad)
                    return grads

                return f
            else:
                return m

        manual_graph_break = not use_ddp_wrapper
        mod = model_class(manual_graph_break=manual_graph_break).to(GPU_TYPE)
        inp = [t.to(GPU_TYPE) for t in mod.get_example_inputs()]
        expected_out = wrap_mod(mod)(*inp)

        fp64_mod = copy.deepcopy(mod).to(torch.float64)
        fp64_inp = [t.to(torch.float64) for t in copy.deepcopy(inp)]
        fp64_out = wrap_mod(fp64_mod)(*fp64_inp)

        if use_ddp_wrapper:
            from torch.nn.parallel import DistributedDataParallel as DDP

            ddp_wrapped_mod = DDP(mod)
            opt_mod = torch.compile(wrap_mod(ddp_wrapped_mod))
        else:
            opt_mod = torch.compile(wrap_mod(mod))
        actual_out = opt_mod(*inp)

        if is_train:
            self.assertTrue(same(expected_out, actual_out, fp64_ref=fp64_out))
        else:
            expected_sum = expected_out.sum()
            actual_sum = actual_out.sum()
            print(f"Expected sum {expected_sum}, actual sum {actual_sum}")
            self.assertTrue(same(expected_out, actual_out, fp64_ref=fp64_out))

    def verify_accuracy_for_infer(self, *args, **kwargs):
        self.verify_accuracy(*args, **kwargs, is_train=False)

    def verify_accuracy_for_train(self, *args, **kwargs):
        self.verify_accuracy(*args, **kwargs, is_train=True)

    @unittest.skipIf(not HAS_NCCL, "requires NCCL")
    def test_2conv_with_graph_break(self):
        """
        Make sure graph break does not cause any accuracy issue.
        """
        self.verify_accuracy_for_infer(Model2Conv)

    @unittest.skipIf(not HAS_NCCL, "requires NCCL")
    def test_3conv_with_graph_break(self):
        class Model(nn.Module):
            def __init__(
                self, dim=512, patch_size=7, kernel_size=7, manual_graph_break=False
            ):
                super().__init__()
                self.seq = nn.Sequential(
                    nn.Conv2d(
                        3, dim, kernel_size=patch_size, stride=patch_size, bias=False
                    ),
                    nn.Conv2d(
                        dim, dim, kernel_size, groups=dim, padding="same", bias=False
                    ),
                )
                self.conv = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
                self.manual_graph_break = manual_graph_break

            def forward(self, x):
                x = self.seq(x)
                if self.manual_graph_break:
                    torch._dynamo.graph_break()
                x = self.conv(x)
                return x

            def get_example_inputs(self):
                return (torch.randn(2, 3, 16, 16),)

        self.verify_accuracy_for_infer(Model)

    @torch.no_grad()
    def test_keep_output_layout_infer(self):
        class Model(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.conv = nn.Conv2d(
                    3, 128, kernel_size=3, padding=1, stride=1, bias=False
                )

            def forward(self, x):
                x = self.conv(x)
                return x

            def get_example_inputs(self):
                return (torch.randn(2, 3, 5, 5),)

        mod = Model().to(GPU_TYPE)
        inp = [t.to(GPU_TYPE) for t in mod.get_example_inputs()]
        out = mod(*inp)

        opt_mod = torch.compile(mod)
        opt_out = opt_mod(*inp)

        # We should be able to do view on eager output
        out.view(5, -1)

        # We should be able to do view on the output of the optimized module
        # Note that if the output is channels last, the view op will fail.
        opt_out.view(5, -1)

    def test_keep_output_layout_with_freezing(self):
        with config.patch(
            {
                "freezing": True,
            }
        ):
            self.test_keep_output_layout_infer()

    @unittest.skipIf(not HAS_NCCL, "requires NCCL")
    def test_training_acc(self):
        self.verify_accuracy_for_train(Model2Conv)

    def test_mutate_view(self):
        """
        The GraphModule passed to GraphLowering init method is like:
        https://gist.github.com/shunting314/07228313fd017e2267101ff32edc6d64

        It shows that we will call copy_ to update the argument in the end. This
        guarantees the correctnesss.
        """

        @torch.compile
        def f(x):
            y = x.view(3, 2)
            y.mul_(2)

        x = torch.ones(2, 3).to(GPU_TYPE)
        f(x)
        self.assertTrue(torch.equal(x, torch.ones(2, 3).to(GPU_TYPE) * 2))

    def test_mutate_base(self):
        """
        The GraphModule passed to GraphLowering init method is like:
        https://gist.github.com/shunting314/fd60fe11d1f844c6db76aba7b06811bc

        It shows that the output of the graph is the mul node which contains
        the update we applied to the base tensor.
        """

        @torch.compile
        def f(x):
            y = x.view(3, 2)
            x.mul_(2)
            return y

        x = torch.ones(2, 3).to(GPU_TYPE)
        y = f(x)
        self.assertTrue(torch.equal(y, torch.ones(3, 2).to(GPU_TYPE) * 2))

    @unittest.skipIf(not HAS_NCCL, "requires NCCL")
    @tf32_off()
    def test_mutate_base_for_conv_output(self):
        class Model(nn.Module):
            def __init__(self, manual_graph_break=False):
                super().__init__()
                self.conv = nn.Conv2d(3, 512, kernel_size=3, stride=2, bias=False)

            def forward(self, x):
                x = self.conv(x)
                y = x.view(-1)
                x.mul_(2)
                return y

            def get_example_inputs(self):
                return (torch.rand(2, 3, 16, 16),)

        self.verify_accuracy_for_infer(Model)

    @unittest.skipIf(not HAS_NCCL, "requires NCCL")
    @tf32_off()
    def test_mutate_view_for_conv_output(self):
        class Model(nn.Module):
            def __init__(self, manual_graph_break=False):
                super().__init__()
                self.conv = nn.Conv2d(3, 512, kernel_size=3, stride=2, bias=False)

            def forward(self, x):
                x = self.conv(x)
                y = x.view(-1)
                y.mul_(2)
                return x

            def get_example_inputs(self):
                return (torch.rand(2, 3, 16, 16),)

        self.verify_accuracy_for_infer(Model)

    def test_dynamic_shape_specialization(self):
        """
        Previously in aot_autograd.py we compare strides of FakeTensor
        with real tensor. That cause dynamic dimensions of the FakeTensor
        being specialized to static shapes. This test protects against that.
        """

        def f(a, b):
            x = a.sin()
            y = b.cos()
            z = x + y
            return z

        for size in [4, 8, 16]:
            a = torch.randn(2, size, requires_grad=True).to(GPU_TYPE)
            b = torch.randn(2, size).to(GPU_TYPE)
            actual = torch.compile(f, dynamic=True)(a, b)
            self.assertTrue(torch.allclose(f(a, b), actual))

            # Trigger the compiling of the backward graph
            actual.sum().backward()

    def test_nll_loss_backward(self):
        """
        Repro for issue https://github.com/pytorch/pytorch/issues/120759

        The CUDA implementation of aten.nll_loss2d_backward.default requires
        the self tensor (whose layout will be used to create grad_input)
        to be contiguous. Layout optimization may change the self tensor's layout
        and cause failure. We fix that by adding layout constraints to the
        fallback of aten.nll_loss2d_backward.default .
        """

        class MyModel(torch.nn.Module):
            def __init__(self, input_dim, num_classes):
                super().__init__()
                self.conv = torch.nn.Conv2d(1, num_classes, 3, 1, padding="same")
                self.out = torch.nn.Linear(input_dim * num_classes, num_classes)

            def forward(self, x: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
                x = self.conv(x)
                b, c, t, f = x.size()
                x = self.out(x.reshape(b, t, c * f))
                logits = x.reshape(x.size(0), x.size(2), x.size(1))
                loss = torch.nn.functional.cross_entropy(logits, targets)
                return loss

        device = GPU_TYPE
        batch_size = 48
        seq_len = 144
        input_dim = 39
        num_classes = 111

        model = MyModel(input_dim, num_classes)
        model.to(device)

        opt_model = torch.compile(model)  # noqa: F841

        x = torch.ones((batch_size, 1, seq_len, input_dim), device=device)
        targets = torch.randint(
            0, num_classes - 1, (batch_size, seq_len), device=device, dtype=torch.int64
        )

        loss = model(x, targets)
        loss.backward()

        ref = model(x, targets)
        self.assertTrue(torch.allclose(ref, loss))



    def test_conv1d_with_sdpa_disables_channels_last_on_cuda(self):
        from torch._inductor.utils import run_and_get_code

        if GPU_TYPE != "cuda":
            self.skipTest("CUDA Conv1d + SDPA test")

        class Model(nn.Module):
            def __init__(self, d=192, nh=6):
                super().__init__()
                self.nh, self.hd = nh, d // nh
                self.qkv = nn.Linear(d, 3 * d, bias=False)
                self.conv = nn.Conv1d(d, d, kernel_size=3, padding=1, groups=d)

            def forward(self, x):
                b, t, d = x.shape
                qkv = self.qkv(x).view(b, t, 3, self.nh, self.hd)
                q, k, v = (qkv[:, :, i].transpose(1, 2) for i in range(3))
                o = torch.nn.functional.scaled_dot_product_attention(q, k, v)
                return self.conv(
                    o.transpose(1, 2).contiguous().view(b, t, d).transpose(1, 2)
                )

        torch.manual_seed(0)
        x = torch.randn(4, 256, 192, device=GPU_TYPE, dtype=torch.bfloat16)
        ref_mod = Model().to(device=GPU_TYPE, dtype=torch.bfloat16)
        opt_mod = copy.deepcopy(ref_mod)

        y_ref = ref_mod(x)
        y_ref.float().pow(2).mean().backward()

        with config.patch(
            {"layout_optimization": True, "force_layout_optimization": False}
        ):
            torch._dynamo.reset()

            def run_compiled():
                y = torch.compile(opt_mod)(x)
                y.float().pow(2).mean().backward()
                return y

            y_opt, codes = run_and_get_code(run_compiled)

        self.assertEqual(y_opt, y_ref, atol=2e-2, rtol=2e-2)
        joined = "\n".join(codes)
        self.assertNotIn("((4, 6, 256, 32), (49152, 1, 192, 6), torch.bfloat16)", joined)


class TestDecideLayoutOpt(TestCase):
    def test_decide_layout_opt_conv_rank_eligibility(self):
        from torch._inductor.graph import GraphLowering
        from torch._subclasses.fake_tensor import FakeTensorMode

        def make_conv_gm(inp_shape, weight_shape, dev, backward=False):
            gm = torch.fx.GraphModule(torch.nn.Module(), torch.fx.Graph())
            with FakeTensorMode():
                x = torch.empty(inp_shape, device=dev, dtype=torch.bfloat16)
                w = torch.empty(weight_shape, device=dev, dtype=torch.bfloat16)
                spatial = len(weight_shape) - 2
                stride = [1] * spatial
                pad = [0] * spatial
                dil = [1] * spatial
                out_pad = [0] * spatial
                if backward:
                    go = torch.empty(inp_shape, device=dev, dtype=torch.bfloat16)
                    n_go = gm.graph.placeholder("go")
                    n_go.meta["val"] = go
                    n_x = gm.graph.placeholder("x")
                    n_x.meta["val"] = x
                    n_w = gm.graph.placeholder("w")
                    n_w.meta["val"] = w
                    conv = gm.graph.call_function(
                        torch.ops.aten.convolution_backward.default,
                        (
                            n_go,
                            n_x,
                            n_w,
                            None,
                            stride,
                            pad,
                            dil,
                            False,
                            out_pad,
                            1,
                            [True, True, False],
                        ),
                    )
                else:
                    n_x = gm.graph.placeholder("x")
                    n_x.meta["val"] = x
                    n_w = gm.graph.placeholder("w")
                    n_w.meta["val"] = w
                    conv = gm.graph.call_function(
                        torch.ops.aten.convolution.default,
                        (n_x, n_w, None, stride, pad, dil, False, out_pad, 1),
                    )
                gm.graph.output(conv)
            gm.recompile()
            return gm

        with config.patch(
            {"layout_optimization": True, "force_layout_optimization": False}
        ):
            # Pure CUDA Conv1d and Conv3d (fwd/bwd) do not use 4D channels_last
            self.assertFalse(
                GraphLowering.decide_layout_opt(
                    make_conv_gm((2, 128, 64), (128, 128, 3), "cuda"),
                    is_inference=False,
                )
            )
            self.assertFalse(
                GraphLowering.decide_layout_opt(
                    make_conv_gm((2, 128, 64), (128, 128, 3), "cuda", backward=True),
                    is_inference=False,
                )
            )
            self.assertFalse(
                GraphLowering.decide_layout_opt(
                    make_conv_gm((2, 128, 4, 8, 8), (128, 128, 3, 3, 3), "cuda"),
                    is_inference=False,
                )
            )
            # CUDA Conv2d (batched 4D and unbatched 3D input with 4D weight) stays enabled
            self.assertTrue(
                GraphLowering.decide_layout_opt(
                    make_conv_gm((2, 128, 8, 8), (128, 128, 3, 3), "cuda"),
                    is_inference=False,
                )
            )
            self.assertTrue(
                GraphLowering.decide_layout_opt(
                    make_conv_gm((128, 8, 8), (128, 128, 3, 3), "cuda"),
                    is_inference=False,
                )
            )
            self.assertTrue(
                GraphLowering.decide_layout_opt(
                    make_conv_gm(
                        (2, 128, 8, 8), (128, 128, 3, 3), "cuda", backward=True
                    ),
                    is_inference=False,
                )
            )
            # XPU promotes batched Conv1d to Conv2d (kernel/conv.py) so stays enabled
            self.assertTrue(
                GraphLowering.decide_layout_opt(
                    make_conv_gm((2, 128, 64), (128, 128, 3), "xpu"),
                    is_inference=False,
                )
            )
            # CPU MKLDNN Conv1d preserves existing behavior
            if torch.backends.mkldnn.enabled and torch.backends.mkldnn.is_available():
                self.assertTrue(
                    GraphLowering.decide_layout_opt(
                        make_conv_gm((2, 128, 64), (128, 128, 3), "cpu"),
                        is_inference=False,
                    )
                )


if __name__ == "__main__":
    if HAS_GPU:
        run_tests()
