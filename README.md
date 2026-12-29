# Urban Traffic: AI signals for south London

Traffic lights can't see traffic. This project gives them eyes: it reads about 50 live public CCTV cameras, models the traffic on real London streets, and runs two copies of the same city side by side, one with fixed-time signals and one with AI signals.

[![Preview: cameras, two cities, breakdown detection, ambulance and results](docs/images/preview.gif)](https://cdn.jsdelivr.net/gh/Abubakrog/urban-traffic@main/docs/demo.mp4)

**[Watch the one-minute demo video](https://cdn.jsdelivr.net/gh/Abubakrog/urban-traffic@main/docs/demo.mp4)** (with sound), or [download it](docs/demo.mp4).

## Results

In 15 paired simulations with identical traffic, AI signals were compared with fixed timings tuned for the evening peak.

| | Result |
|---|---|
| Time in traffic | **About 10% less**, and better in all 15 pairs (0.4% to 15%) |
| Ambulance time to hospital | **About 4% faster on average**; slowest trip cut from 16:53 to 10:41 |
| Hidden breakdowns found | 67 of 76, typically within 60 seconds |
| 15-minute jam forecast | AUC 0.93, against 0.86 for assuming nothing changes |

These are simulation results. Nothing here controls a real traffic light.

## What it does

<table>
<tr>
<td width="50%" valign="top"><img src="docs/images/cameras.jpg" alt="Five camera views with vehicles outlined"><br><b>Live cameras.</b> Vehicles are detected and tracked in Transport for London (TfL) clips.</td>
<td width="50%" valign="top"><img src="docs/images/two-cities.jpg" alt="Split map of fixed timing and AI signals"><br><b>Fair comparison.</b> The same streets and the same traffic, under two sets of signals.</td>
</tr>
<tr>
<td width="50%" valign="top"><img src="docs/images/breakdown.jpg" alt="Map with a blockage label on Stockwell Road"><br><b>Breakdown detection.</b> The system finds a blocked road by itself and sends drivers around it.</td>
<td width="50%" valign="top"><img src="docs/images/ambulance.jpg" alt="Ambulance route with the lights ahead turning green"><br><b>Ambulance priority.</b> Lights turn green ahead of the ambulance and queues clear before it arrives.</td>
</tr>
<tr>
<td width="50%" valign="top"><img src="docs/images/forecast.jpg" alt="Map with the 15-minute forecast selected"><br><b>Jam forecast.</b> Congestion 5, 10 and 15 minutes ahead.</td>
<td width="50%" valign="top"><img src="docs/images/routes.jpg" alt="Three routes drawn across the map"><br><b>Alternative routes.</b> Up to three different ways, ranked on current and forecast speeds.</td>
</tr>
</table>

## Run it

You need Python 3.10 or newer. An NVIDIA GPU speeds up camera analysis but is optional.

```bash
git clone https://github.com/Abubakrog/urban-traffic.git
cd urban-traffic
python -m pip install -r requirements.txt
python server.py
```

Open http://localhost:8000. On the first start, camera results take a few minutes to appear while the vehicle detector (19 MB) downloads. No API keys are needed. Set the `PORT` environment variable to use another port.

### Try this first

1. **Overview:** compare the two cities, and switch the map between them at the top.
2. **Cameras:** click a black circle to see that camera's latest clip.
3. **Breakdown:** click a busy road, then **Break a vehicle down here**, and wait for the red "Blockage" label.
4. **Ambulance:** choose where the patient is and watch both cities race to A&E.
5. **Routes:** pick a start and an end.
6. **Scenarios:** use the menu at the top for evening peak, midday, breakdowns, Oval match day and a road closure.

## How it works

```mermaid
flowchart LR
    A[TfL cameras] --> B[Detect and track vehicles]
    B --> C[Compare with each camera's usual level]
    D[Official traffic counts] --> E[Traffic demand]
    C --> E
    E --> F[City with fixed signals]
    E --> G[City with AI signals]
    H[Jam forecast] --> G
    F --> I[Live map]
    G --> I
```

| Requirement | How it is met | Code |
|---|---|---|
| Traffic data | TfL camera clips and road closures, plus Department for Transport counts | [`engine/vision.py`](engine/vision.py), [`pipeline/build_demand.py`](pipeline/build_demand.py) |
| Congestion prediction | Gradient-boosted trees that use each road and its neighbours | [`pipeline/train_forecast.py`](pipeline/train_forecast.py) |
| Accident and blockage detection | A queue stands still for 45 seconds with clear road ahead of it | [`engine/sim.py`](engine/sim.py), `Sim._detect` |
| Signal optimisation | Each junction picks the most useful green every second, with safe amber and all-red gaps | `Sim._control` |
| Multi-junction coordination | A junction holds back traffic when the next road is full or about to jam | `Sim._control` |
| Not moving the jam elsewhere | Detours are spread out, and each diverted driver makes that detour less attractive to the next | `Sim._divert` |
| Emergency priority | Live-speed routing plus a green wave that starts earlier when queues are longer | `Sim._emergency` |
| Alternative routes | Up to three distinct routes | `Router.alternatives` |
| City visualisation | A canvas map with no map service | [`web/`](web) |

The area covers Vauxhall, Kennington, Stockwell, Brixton and Camberwell: 4,374 road segments and 67 signalled junctions. Traffic is simulated with [Eclipse SUMO](https://eclipse.dev/sumo/).

<details>
<summary><b>Full benchmark by scenario</b></summary>

Five scenarios, three random seeds and two signal modes make 30 runs of 25 minutes, each after a 10-minute warm-up. The fixed signals use Webster-optimised cycles with coordinated offsets.

| Scenario | Time in traffic, AI vs fixed (range) | Jammed road-minutes removed / added elsewhere | Ambulance to A&E, fixed → AI |
|---|---|---|---|
| Evening peak | -6.5% (-3.8 to -8.9) | 627 / 470 | 5:40 → 5:24 |
| Midday | -12.4% (-11.8 to -13.4) | 326 / 151 | 5:12 → 5:19 |
| Breakdowns | -12.0% (-11.2 to -13.5) | 593 / 331 | 5:39 → 5:16 |
| Oval match day | -4.9% (-0.4 to -7.8) | 530 / 497 | 6:29 → 5:55 |
| Road closed | -14.2% (-13.3 to -15.3) | 390 / 147 | 5:56 → 5:45 |

Breakdown detection was tested separately, with about one false alarm per simulated hour. The raw benchmark output is in [`data/bench`](data/bench).

</details>

## Limits

- **Simulated control.** Real-world gains would need a field trial, and would probably be smaller because real sensors miss vehicles.
- **Cameras set how busy the streets are, not second-by-second control.** Each one provides about ten seconds of video every five minutes.
- **Breakdowns are detected in the simulation, not on the CCTV.**
- **Ambulance gains are modest.** A typical trip is no faster; the benefit is in avoiding very slow ones. In light midday traffic AI was slightly slower.
- **Some jams move.** AI removes more than it adds in every scenario, but on match days the two nearly cancel out.
- **Traffic is scaled to 70% of official counts,** because the imported map lacks some turning lanes. Night-time demand is assumed.
- **Long runs clog up.** Rush-hour traffic keeps arriving, so restart a scenario after about an hour of simulated time.
- **Pedestrians, cyclists and bus stops are not modelled.**

## Development

```bash
python -m unittest discover tests        # 6 tests, under a minute
python pipeline/benchmark.py all         # rerun the 30 benchmark runs
```

| Folder | Contents |
|---|---|
| `engine/` | Simulation, signal control, detection, routing and camera analysis |
| `pipeline/` | Builds the map, traffic demand, fixed timings and forecast model |
| `web/` | The browser app |
| `data/` | Road network, traffic counts and benchmark results |
| `models/` | The trained forecast model |

To rebuild the data, run these in order from `pipeline/`: `build_net.py` (needs OpenStreetMap tiles in `data/raw/osm`), `build_demand.py`, `tune_baseline.py`, `make_training.py` with several seeds, then `train_forecast.py`.

## Data and licences

- Powered by TfL Open Data. Contains OS data © Crown copyright and database rights.
- Map data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), ODbL.
- Traffic counts: Department for Transport, Open Government Licence.
- Simulator: Eclipse SUMO, EPL-2.0. Font: Instrument Sans, SIL Open Font License.
- Vehicle detector: Ultralytics YOLO11, **AGPL-3.0**. Check its terms before any commercial or closed-source use.
