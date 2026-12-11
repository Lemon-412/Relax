# Copyright (c) 2026 Relax Authors. All Rights Reserved.

"""CPU native-loader coverage; logical ranks are not a 32-GPU qualification."""

import copy
import random
import sys
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp


class RankCoordinate:
    def __init__(self, rank, size):
        self.index = rank
        self.count = size

    def rank(self):
        return self.index

    def size(self):
        return self.count


class TinyModel(torch.nn.Linear):
    def state_dict_for_save_checkpoint(self):
        return self.state_dict()


@pytest.fixture
def runtime(tmp_path, monkeypatch):
    native = pytest.importorskip("megatron.training.checkpointing")
    from megatron.core import parallel_state, rerun_state_machine
    from megatron.core.tensor_parallel import random as rng_module
    from megatron.training import global_vars
    from megatron.training.argument_utils import pretrain_cfg_container_from_args
    from megatron.training.arguments import parse_args, validate_args

    monkeypatch.setenv("RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "1")
    cli = (
        "--num-layers 1 --hidden-size 4 --num-attention-heads 1 --seq-length 8 "
        "--max-position-embeddings 8 --micro-batch-size 1 --global-batch-size 1 "
        "--train-iters 200 --lr 0.001 --save-interval 5 --no-save-optim --no-load-optim "
        "--tokenizer-type NullTokenizer --vocab-size 8 --ckpt-format torch"
    )
    monkeypatch.setattr(sys, "argv", ["rng_cpu", *cli.split(), "--load", str(tmp_path), "--save", str(tmp_path)])
    for name in ("_GLOBAL_ARGS", "_GLOBAL_RUN_CONFIG", "_GLOBAL_TRAIN_STATE"):
        monkeypatch.setattr(global_vars, name, None)
    monkeypatch.setattr(rerun_state_machine, "_GLOBAL_RERUN_STATE_MACHINE", None)
    monkeypatch.setattr(native, "_CHECKPOINT_VERSION", None)
    original_rng = (random.getstate(), np.random.get_state(), torch.get_rng_state())
    dist.init_process_group(
        "gloo", init_method=(tmp_path / "rendezvous").as_uri(), rank=0, world_size=1, timeout=timedelta(seconds=30)
    )
    try:
        parallel_state.initialize_model_parallel()
        args = parse_args()
        validate_args(args)
        # The CPU model deliberately has no CUDA MFSDP wrapper. Exercise the
        # native fsdp_dtensor IO/selection/setter path on ordinary CPU tensors.
        args.ckpt_format = "fsdp_dtensor"
        args.use_megatron_fsdp = True
        args.strict_fsdp_dtensor_load = False
        args.no_save_rng = args.no_load_rng = False
        global_vars.set_args(args)
        config = pretrain_cfg_container_from_args(args)
        config.finalize()
        global_vars.set_run_config(config)
        global_vars._set_train_state()
        tracker = rng_module.CudaRNGStatesTracker()
        monkeypatch.setattr(rng_module, "_CUDA_RNG_STATE_TRACKER", tracker)
        monkeypatch.setattr(rng_module, "_CUDA_RNG_STATE_TRACKER_INITIALIZED", True)
        cuda = {"state": torch.Generator().manual_seed(1).get_state()}
        monkeypatch.setattr(torch.cuda, "get_rng_state", lambda *a, **kw: cuda["state"].clone())
        monkeypatch.setattr(torch.cuda, "set_rng_state", lambda state, *a, **kw: cuda.update(state=state.clone()))
        original_tensor = torch.tensor

        def cpu_metadata_tensor(*args, **kwargs):
            if kwargs.get("device") == "cuda":
                kwargs["device"] = "cpu"
            return original_tensor(*args, **kwargs)

        monkeypatch.setattr(torch, "tensor", cpu_metadata_tensor)
        yield SimpleNamespace(
            native=native,
            args=args,
            tracker=tracker,
            cuda=cuda,
            directory=tmp_path,
            tp=parallel_state.get_tensor_model_parallel_group(),
            pp=parallel_state.get_pipeline_model_parallel_group(),
            dp=parallel_state.get_data_parallel_group(),
        )
    finally:
        parallel_state.destroy_model_parallel()
        dist.destroy_process_group()
        random.setstate(original_rng[0])
        np.random.set_state(original_rng[1])
        torch.set_rng_state(original_rng[2])


def seed_state(rt, rank):
    random.seed(200 + rank)
    np.random.seed(300 + rank)
    torch.random.default_generator.manual_seed(400 + rank)
    rt.cuda["state"] = torch.Generator().manual_seed(500 + rank).get_state()
    # These are distinct CPU byte payloads, not claims about the CUDA RNG algorithm.
    rt.tracker.set_states(
        {
            name: torch.Generator().manual_seed(seed + rank).get_state()
            for name, seed in [("expert-parallel-rng", 600), ("model-parallel-rng", 700), ("data-parallel-rng", 800)]
        }
    )


def snapshot(rt):
    return (
        random.getstate(),
        np.random.get_state(),
        torch.get_rng_state().clone(),
        rt.cuda["state"].clone(),
        copy.deepcopy(rt.tracker.get_states()),
    )


def assert_snapshot_equal(actual, expected):
    assert actual[0] == expected[0]
    assert actual[1][0] == expected[1][0]
    np.testing.assert_array_equal(actual[1][1], expected[1][1])
    assert actual[1][2:] == expected[1][2:]
    assert torch.equal(actual[2], expected[2])
    assert torch.equal(actual[3], expected[3])
    assert actual[4].keys() == expected[4].keys()
    for name in actual[4]:
        assert torch.equal(actual[4][name], expected[4][name]), name


def save_payload(rt, payload, *, release=False):
    directory = Path(rt.native.get_checkpoint_name(str(rt.directory), 5, release=release, return_base_dir=True))
    model = TinyModel(4, 4)
    state = rt.native.generate_state_dict(rt.args, [model], None, None, payload, iteration=5)
    dcp.save(state, checkpoint_id=directory)
    Path(rt.native.get_checkpoint_tracker_filename(str(rt.directory))).write_text("release" if release else "5")
    return directory, model


def native_load(rt, rank, *, size=32, release=False):
    with torch.random.fork_rng(devices=[]):
        restored = TinyModel(4, 4)
    iteration, _ = rt.native.load_checkpoint(
        [restored],
        None,
        None,
        tp_group=rt.tp,
        pp_group=rt.pp,
        dp_cp_group=RankCoordinate(rank, size),
        dp_group=rt.dp,
    )
    assert iteration == (0 if release else 5)
    return restored


def test_native_loader_restores_all_32_logical_rank_rng_states(runtime):
    rt = runtime
    states, expected = {}, {}
    for rank in range(32):
        seed_state(rt, rank)
        expected[rank] = snapshot(rt)
        states.update(
            rt.native.get_rng_state("fsdp_dtensor", rt.tp, rt.pp, dp_cp_group=RankCoordinate(rank, 32), dp_group=rt.dp)
        )
    assert len(states) == 32
    _, model = save_payload(rt, states)
    for rank in range(32):
        seed_state(rt, 1000 + rank)
        restored = native_load(rt, rank)
        assert_snapshot_equal(snapshot(rt), expected[rank])
        torch.testing.assert_close(restored.weight, model.weight, rtol=0, atol=0)


def test_native_loader_preserves_legacy_payload_with_warning(runtime, capsys):
    rt = runtime
    seed_state(rt, 7)
    expected = snapshot(rt)
    legacy = rt.native.get_rng_state(
        "fsdp_dtensor", rt.tp, rt.pp, dp_cp_group=RankCoordinate(7, 32), dp_group=rt.dp, legacy_fsdp_rng=True
    )
    assert list(legacy) == ["(0, 0)"]
    save_payload(rt, legacy)
    seed_state(rt, 1000)
    native_load(rt, 0)
    assert_snapshot_equal(snapshot(rt), expected)
    assert "cannot guarantee exact RNG resume" in capsys.readouterr().out


@pytest.mark.parametrize("damage", ["rank", "leaf", "grid"])
def test_native_loader_rejects_incomplete_rng_despite_partial_model_load(runtime, damage):
    rt = runtime
    states = {}
    for rank in range(2):
        seed_state(rt, rank)
        states.update(
            rt.native.get_rng_state("fsdp_dtensor", rt.tp, rt.pp, dp_cp_group=RankCoordinate(rank, 32), dp_group=rt.dp)
        )
    if damage == "rank":
        states.pop(next(reversed(states)))
    elif damage == "leaf":
        states[next(reversed(states))][0]["rng_tracker_states"].pop("expert-parallel-rng")
    save_payload(rt, states)
    seed_state(rt, 1000)
    before = snapshot(rt)
    with pytest.raises(dcp.CheckpointException, match="Missing rank-local FSDP RNG state"):
        native_load(rt, 1, size=16 if damage == "grid" else 32)
    assert_snapshot_equal(snapshot(rt), before)


def test_native_loader_skips_rng_for_weights_only_release(runtime):
    rt = runtime
    _, model = save_payload(rt, None, release=True)
    seed_state(rt, 1000)
    before = snapshot(rt)
    restored = native_load(rt, 0, release=True)
    assert_snapshot_equal(snapshot(rt), before)
    torch.testing.assert_close(restored.weight, model.weight, rtol=0, atol=0)
