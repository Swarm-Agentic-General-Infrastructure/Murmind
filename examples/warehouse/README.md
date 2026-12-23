# Warehouse

AMRs move items from pick faces to docks in an 80 m x 80 m warehouse. Each robot follows its own map and sees only neighbors within 3 m. At 60 s fallen racks block the middle cross aisle. A robot learns about the blockage by seeing it or from a neighbor that already knows, and then replans.

![item handoff](figures/item_handoff.gif) ![news spreads](figures/news_spreads.gif)

*Mixed-fleet run rendered in Isaac Sim. Left, an arm-AMR picks an item from the rack and hands it to an AMR. Right, a robot dog spots the blockage and the news passes from robot to robot (orange lights mark robots that know).*

Two scripts:

- `warehouse.py`: AMRs only.
- `warehouse_fleet.py`: a mixed fleet. Mobile arm-AMRs hand items to AMRs, robot dogs patrol and are the only robots that recognize the blockage, and humanoids take the items off at the docks. Every handoff happens between neighbors.

## Run

```bash
python examples/warehouse/warehouse.py --n 700 --seconds 300 --block-at 60 --out traffic.jsonl
python examples/warehouse/warehouse_fleet.py --amr 400 --seconds 300 --out fleet.jsonl
```

Add `--record run.mrec` to either one to record it for replay.

`warehouse.py` is also a scenario file, `examples/scenarios/warehouse.yaml`, with the same results for the same seed: the racks, the fallen rack (an obstacle the schedule switches on), each robot's two maps and the robots are declared there, and the task logic and the spread of the news run in `warehouse_hook.py`.

```bash
murmind run examples/scenarios/warehouse.yaml --set vars.n=700 duration=300 vars.block_at=60 --out runs/warehouse
```

## What you get

**AMRs only** (700 AMRs, 300 s, about 4x real time on one A100 40GB)

| Metric | Value |
|---|---|
| Deliveries to the docks | 182 |
| AMRs that know about the blockage, 35 s after it happens | 100% |
| AMRs in the blocked cross aisle | about 330 before, about 55 at the end |

![traffic](figures/traffic.png)

**Mixed fleet** (400 AMRs, 30 arm-AMRs, 16 robot dogs, 30 humanoids, 300 s, about 13x real time on one A100 40GB)

| Metric | Value |
|---|---|
| Arm-AMR to AMR handoffs | about 310 |
| AMR to humanoid handoffs at the docks | about 125 |
| Time from blockage until every robot knows | about 75 s |

![fleet](figures/fleet.png)

Robot models in the renders: Unitree Go2, Unitree G1 (BSD-3-Clause) and Stanford TidyBot (MIT), from MuJoCo Menagerie.
