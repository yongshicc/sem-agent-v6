# Competition experience and offline validation

## Actual earlier formal result

The previous agent solved one of the eight selected formal challenges, Cracked pad, earning **573.11 points**. The official result was recorded before the v6 changes. The other seven were not solved.

| Challenge | Earlier official status | Relevant observation |
|---|---|---|
| Missing pillars | Failed | The reported charge drift was about 16.5 µm at a coordinate tolerance of 3 µm. |
| Unetched film | Failed | The submitted dimension was from a square beside the lens; surrounding lens structure was insufficiently established. |
| Particle diameter | Abandoned | Component segmentation and circularity checks rejected images; a later radial estimate was possible offline. |
| Cracked pad | Solved | Successful visual identification, centring and server-confirmed result. |
| Pillar taper | Abandoned | Insufficiently resolved top and base edges for a reliable geometric estimate. |
| Open track | Time exhausted | Repeated crops and proposals at track/step boundaries consumed search time. |
| Short circuit | Failed | Charge drift exceeded the submicrometre coordinate tolerance. |
| Electrode gap | Time exhausted | Scans extended outside the active comb; coverage of the two banks was inefficient. |

These observations motivated the v6 changes. They do not prove that the new version would have solved the failed tasks.

## Historical-image replay

The radial outer-edge estimator was run offline on two already acquired formal Particle diameter frames. Both use the image-associated field of view and full-resolution grayscale image.

| Frame | Diameter estimate | Image-derived uncertainty |
|---|---:|---:|
| First image, 2,000× | 10.2367 µm | 0.6201 µm |
| Second image, 2,000× | 10.3185 µm | 0.9302 µm |

The estimates differ by approximately 0.80%. This is a repeatability check, not a confirmed correct answer or accuracy measurement. No attempt was made to submit the replay estimates.

## Automated checks

All 24 offline unit tests passed. The suite covers all nine profile tool paths using mocked verdicts, stale image rejection, preserved same-session measurements, corroborated radial estimates, submission action reservation, excessive charge drift, weak gun signal, ambiguous submission protection, flat stage geometry, circular lens boundaries, hollow-particle measurements, track endpoints, 429 session-limit handling, direct Resume IDs and practice discovery.

Raw competition images and session logs are kept in the original local project. No credentials, original session IDs, or archived submissions are included in this release.
