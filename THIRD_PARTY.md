# Third-party and derived material

The code written for this project is Copyright (C) 2026 Parth Mishra and licensed under the GNU General Public License, version 3 or
(at your option) any later version (`LICENSE`). **That licence does not cover the material listed here**, except where a row says so.
Notices are kept in this file, and the listed source files were not edited.

## Code and libraries

| file | source | licence | notice |
|---|---|---|---|
| `src/ec418/segmentation/lr_hsmm.py` | Python port of the Logistic Regression-HSMM segmentation code by David Springer, PhysioNet `hss` v1.0 (https://physionet.org/content/hss/1.0/, DOI 10.13026/vnt9-kf93). Method: Springer, Tarassenko, Clifford, IEEE TBME 63(4):822-832, 2016 | GPL-3.0-or-later (the original files say "either version 3 of the License, or any later version"; `viterbi_Springer.c` has no notice of its own and is covered by the licence file of the release) | Copyright (C) 2016 David Springer. Port and changes: Copyright (C) 2026 Parth Mishra |
| `src/ec418/wavelets/dwtr_port.py` | NumPy port of `dwtr.m` (and `wavelet_entropy.m`) from https://github.com/chihoon1/Murmur, commit 56b9846 | MIT for the original | MIT notice below |
| `references/baseline_repo/` | copy of parts of https://github.com/chihoon1/Murmur, commit 56b9846 | MIT | `references/baseline_repo/LICENSE`, Copyright (c) 2023 Chihoon Lee |
| `references/official_eval/` | https://github.com/physionetchallenges/evaluation-2022, commit e5540fb, unmodified | BSD-2-Clause | `references/official_eval/LICENSE`, Copyright (c) 2022 PhysioNet/Computing in Cardiology Challenges |
| `tools/weka.jar` | WEKA 3.9.7, University of Waikato, from the python-weka-wrapper3 0.3.3 source package on PyPI | GPL-3.0 (stated on Maven Central for weka-dev 3.9.7) | licence text: `LICENSE`. Source code: https://repo1.maven.org/maven2/nz/ac/waikato/cms/weka/weka-dev/3.9.7/weka-dev-3.9.7-sources.jar |
| `tools/mtj.jar` | matrix-toolkits-java, same package; source: https://github.com/fommil/matrix-toolkits-java | GNU LGPL (stated in the `pom.xml` inside the jar, without a version) | `licenses/LGPL-3.0.txt` together with `LICENSE` |
| `tools/core.jar` | netlib-java `core` 1.1.2 (same SHA-1 as on Maven Central) | BSD-3-Clause (parent `pom.xml`) | `licenses/BSD-3-Clause-netlib.txt` |
| `tools/arpack_combined.jar` | F2J translation of BLAS, LAPACK and ARPACK (https://www.netlib.org/java/f2j/), same package | BSD (stated on Maven Central for `arpack_combined_all` 0.1; the jar here is not byte-identical to that file and has no licence text) | `licenses/BSD-3-Clause-netlib.txt` for the netlib code |

`src/ec418/weka/WekaBatchRunner.java` is project code that uses the WEKA library.

## Data, derived data and references: not covered by the project licence

| material | source and terms |
|---|---|
| CirCor DigiScope data and everything derived from it (`data/processed/`, features and segmentations, predictions, feature tables in `references/baseline_repo/`, ARFF files in `weka_demo/`) | https://physionet.org/content/circor-heart-sound/1.0.3/, Open Data Commons Attribution License v1.0. Cite Oliveira et al., IEEE JBHI 26(6):2524-2535, 2022 |
| PhysioNet/CinC Challenge 2016 data and everything derived from it (for example `results/tables/p7b/`, `results/tables/p7d/cincseg_model.json`) | https://physionet.org/content/challenge-2016/1.0.0/, Open Data Commons Attribution License v1.0. Cite Liu et al., Physiol. Meas. 37(12):2181-2213, 2016 |
| ZCHSound features and per-recording scores (`data/processed/zch_*`, `results/predictions/p3_external_zch_scores.csv`, copies in `results/p3_cloud_reference/`) | Jia et al., IEEE TBME 71(8):2278-2286, 2024. Terms of the data are unclear (`docs/P7D_EXTERNAL_ACCESS.md`). No licence is granted here |
| Literature material (`references/g3b/`: abstracts, quoted passages, Google Scholar screenshots; quotations in `docs/`) | rights stay with the authors, publishers and Google. No licence is granted here |

The raw datasets are not in this repository.

## MIT notice for `src/ec418/wavelets/dwtr_port.py`

```
MIT License

Copyright (c) 2023 Chihoon Lee

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
