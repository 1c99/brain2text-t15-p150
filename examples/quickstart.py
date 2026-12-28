"""Decode one recorded validation trial to phonemes, in fp32 on the CPU or on a p150a.

    python examples/quickstart.py --ckpt t15_pretrained_rnn_baseline.zip --data hdf5_data_final [--backend tt]

The checkpoint and the data are the CC0 files of Dryad doi:10.5061/dryad.dncjsxm85; README.md says how to get them.
`--backend tt` needs the tt-metal Python environment at the pinned commit and a p150a.
"""

import argparse

import torch

from tt_brain2text import arch, ctc, data, preprocess, reference, weights


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True, help="the baseline checkpoint zip")
    ap.add_argument("--data", required=True, help="the hdf5_data_final folder")
    ap.add_argument("--backend", choices=["cpu", "tt"], default="cpu")
    args = ap.parse_args()

    sd = weights.load_checkpoint(args.ckpt)
    trial = data.load_split(args.data, "val", limit_per_session=1)[0]  # the first trial of the first session
    x = torch.from_numpy(trial.features)  # (T, 512), one row per 20 ms bin

    if args.backend == "cpu":
        logits = reference.run_trial(reference.build(sd), x, trial.day)
    else:
        from tt_brain2text._vendor.tt_med_common.device import open_p150
        from tt_brain2text.tt.decoder import DeviceDecoder

        with open_p150(trace_region_size=64 << 20) as device:
            decoder = DeviceDecoder(device, weights.layout(sd, trial.day))
            try:
                decoder.step_eager(torch.zeros(arch.PATCH, arch.NEURAL_DIM))  # compile the programs
                decoder.capture()  # record one step as a metal trace; this also freezes the GC
                logits = decoder.run(preprocess.smooth(x))
            finally:
                decoder.release()  # frees the trace and unfreezes the GC, also on an error

    print("trial  ", trial.tag)
    print("true   ", ctc.symbols(trial.phonemes))
    print("decoded", ctc.symbols(ctc.greedy(logits.numpy())))


if __name__ == "__main__":
    main()
