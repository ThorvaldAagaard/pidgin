#!/usr/bin/env python3
"""Write Creole's serving weights from training checkpoints (docs/creole.md).

    python scripts/export_creole.py --bid BID.pt --init INIT.pt --belief M2.pt --out server/models

--bid      a Creole joint-net checkpoint (RL or supervised; {"net", "args"?})
--init     the supervised checkpoint whose "args" describe the architecture, for RL snapshots without args
--belief   an m2 belief checkpoint ({"net", "init"}); its "init" (or --belief-init) holds the width settings
Writes creole_bid_<name>.pt and creole_belief_<name>.pt with only the weights the server reads, and
prints the two file names for server/models/teams.json.
"""
from __future__ import annotations

import argparse
import os

import torch

ARCH = ("d_model", "n_layers", "n_heads", "card_dim", "card_layers")
JOINT_KEEP = ("inp.", "tok.", "who.", "pos.", "sys_us.", "sys_them.", "core.", "ln.", "card_id.", "card_in.",
              "card_ctx.", "card_enc.", "card_ln.", "query.", "key.", "call.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bid", required=True)
    ap.add_argument("--init")
    ap.add_argument("--belief", required=True)
    ap.add_argument("--belief-init")
    ap.add_argument("--bid-name", help="default: the --bid file's stem")
    ap.add_argument("--belief-name", help="default: m2_s<step>")
    ap.add_argument("--out", default="server/models")
    a = ap.parse_args()

    ck = torch.load(a.bid, map_location="cpu", weights_only=False)
    args = ck.get("args") or {}
    if not all(k in args for k in ARCH):
        if not a.init:
            raise SystemExit("--bid has no architecture args: pass --init")
        args = torch.load(a.init, map_location="cpu", weights_only=False)["args"]
    net = {k: v for k, v in ck["net"].items() if k.startswith(JOINT_KEEP)}
    bid_name = f"creole_bid_{a.bid_name or os.path.splitext(os.path.basename(a.bid))[0]}.pt"
    torch.save({"net": net, "args": {k: args[k] for k in ARCH}}, os.path.join(a.out, bid_name))

    st = torch.load(a.belief, map_location="cpu", weights_only=False)
    init = a.belief_init or st["init"]
    cfg = torch.load(init, map_location="cpu", weights_only=False)["cfg"]
    bel = {k: v for k, v in st["net"].items() if k.startswith(("core.", "belief."))}
    bel_name = f"creole_belief_{a.belief_name or 'm2_s%d' % st.get('step', 0)}.pt"
    torch.save({"net": bel, "cfg": {k: cfg[k] for k in ("width", "blocks", "hidden")},
                "systems": st.get("systems")}, os.path.join(a.out, bel_name))
    print(f'teams.json: "bid": "{bid_name}", "play": "{bel_name}"')


if __name__ == "__main__":
    main()
