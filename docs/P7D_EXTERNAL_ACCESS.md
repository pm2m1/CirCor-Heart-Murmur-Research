# P7D_EXTERNAL_ACCESS: ZCHSound and BMD-HS, access check only

Checked 2026-12-25 from the authors' own pages. No audio was downloaded, no terms were accepted and no form was sent.

| | ZCHSound (Jia et al., IEEE TBME 71(8):2278–2286, 2024) | BMD-HS (Ali et al., arXiv 2409.00724v1) |
|---|---|---|
| Download route | Paper: `http://zchsound.ncrcch.org.cn/`. On the check date the site was not reachable: it redirected to a DNS provider's block page (`dnspod.qcloud.com/static/webblock.html`), and one HTTPS request got a certificate for another domain. The GitHub repository `WeiJieOvO/ZCHSound-Dataset` offers `ZCHSound.zip` by Git LFS and lists the paper's DOI and that site | The abstract's repository, `mHealthBuet/BMD-HS-Dataset`, returns 404. The arXiv HTML link target `sani002/HS-Dataset` redirects to `sani002/BMD-HS-Dataset`, which is public |
| Licence of the data | **Unclear.** Repository: "Please refer to the paper and the original project website for usage terms." The paper says "This work is licensed under a Creative Commons Attribution 4.0 License", which is the article's licence; it does not separately license the data | `LICENSE`: "This dataset is licensed under the Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International License (CC BY-NC-ND 4.0)." The arXiv article is CC BY-NC-SA 4.0 |
| Version | none stated; no release; last commit 2026-10-21 | none stated; no release; last commit 2026-03-19 |
| Subject IDs | One recording per participant (941 participants and 941 recordings in the clean set) | `patient_id` in `train.csv`, 8 recordings per patient |
| Classes | Clean: normal 533, VSD 187, ASD 119, PFO 70, PDA 32. Noisy (newborns): normal 160, ASD 102, PFO 35, VSD 14, PDA 7 | `train.csv`: 109 patients: normal 21, AS 8, AR 7, MR 11, MS 11, multi-disease 50, N/A 1; 872 recordings. The paper says 108 patients and 864 recordings; the README also says 59 patients |
| Sampling rate | 8000 Hz | 4 kHz |
| Duration | 11 to 30 s | 20 s |
| Labels | Diagnosis from ultrasound and heart sound, set by cardiac surgeons. Not a murmur label | Valve disease, "verified through an echocardiogram". Not a murmur label |
| Cardiac phase labels | none described as released | none described |

Neither cohort has a murmur label in the sources read, so neither matches the CirCor endpoint directly.

**For the record:** Phase 3 already used a copy of ZCHSound from that GitHub repository and recorded the data licence as CC BY 4.0
(`results/logs/p3_mac_zchsound.txt`). The sources read here support that licence for the article, not explicitly for the data.
The clean and noisy class counts above agree with the Phase-3 file.
