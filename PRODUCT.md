# Vision Workbench pilot

## Scope

One station, one authorized camera or local replay, with exemplar-based part
tracking and directional counting. General tracking and plate OCR remain optional
layers. The browser dashboard is local-only; do not expose it on a network.
This is a monitoring tool, not a safety interlock or machine controller.

## Pilot acceptance

1. Record separate reference and evaluation footage with permission. Label at
   least 200 physical crossings across two shifts, including lookalikes, overlap,
   glare and interruptions. Score missed, duplicate and false events separately.
2. Product targets for the first station: at least 98% crossing recall and 99%
   crossing precision, and p95 visible-to-confirmed latency below 500 ms at the
   actual belt speed. Measure capture drops separately from inference time.
3. Run on the RTX 5060 for four hours. Record peak VRAM, host RAM, preview lag
   and dropped frames. Disconnect the camera, then verify recovery without
   counting across the outage. Session counts reset; the opt-in shift database should retain prior crossings.
4. Before a customer rollout, verify shift export with shift leads, then add station-specific calibration
   and operator runbooks. Review dependencies and
   model/weight redistribution rights before shipping. Keep plate images and
   identifiers out of factory exports unless expressly required and approved.

## Run the regression checks

```sh
python -m pip install -r requirements.txt onnxruntime==1.24.4 pytest httpx
python -m pytest -q
```

Tests cover the labeled synthetic conveyor and the actual dashboard entry
point, using a synthetic camera disconnect/reconnect instead of a physical
camera. They are not a throughput or optical-quality claim.
