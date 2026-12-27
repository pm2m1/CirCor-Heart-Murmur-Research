# AI use (for the acknowledgement)

- Setup (template, design figure, table layout, number sheet, checker): made with Claude Code.
- Data; Segmenter and models: written by Parth, as he confirmed on 2026-12-26; Claude (chat) supplied the question list and facts, checked the text against the code, and made small wording corrections.
- Label changes: written by Parth, as he confirmed on 2026-12-26; Claude (chat) supplied the questions and facts and made small wording corrections.
- Segmenter and models: Claude rewrote two sentences (the window selection sentence and the 34-feature sentence) to match the code.
- Evaluation: written by Parth, as he confirmed on 2026-12-26; Claude (chat) supplied the questions and facts and made small wording corrections.
- Results, Original labels: written by Parth, as he confirmed on 2026-12-26; Claude (chat) supplied the questions and facts and made small wording corrections.
- Results, Exchanged labels: written by Parth, as he confirmed on 2026-12-26; Claude (chat) supplied the questions and facts and made small wording corrections.
- Evaluation (sentences on cross-validation, thresholds, score averaging and the asterisk); Results, Shifted labels; Results, Replacement segmenter: written by Parth, as he confirmed on 2026-12-26; Claude (chat) supplied the questions and numbers, made small wording corrections, and wrote the sentence on random label changes (Evaluation). That averaging sentence has since been replaced by one Parth wrote himself.
- Discussion: written by Parth, as he confirmed on 2026-12-26; Claude (chat) supplied the questions and facts and made small wording corrections.
- Introduction, paragraph 3: written by Parth; Claude (chat) checked it against the three papers.
- Literature search: Parth used Claude and ChatGPT to find sources.
- Introduction, paragraphs 1, 2 and 4: written by Parth, as he confirmed on 2026-12-26; Claude (chat) supplied the questions and facts and made small wording corrections.
- Figure and table captions: written by Parth, as he confirmed on 2026-12-26; Claude (chat) supplied the questions and facts and made small wording corrections.
- Title, abstract, Fig. 2 caption addition, CNN training sentence (Segmenter and models), replacement-segmenter sentence (Label changes), window-selector sentence (Discussion), Conclusion and acknowledgement: written by Parth, as he confirmed on 2026-12-26; Claude (chat) supplied the questions and facts and made small wording corrections.
- Segmenter and models: Claude (chat) rewrote the window-selection sentence a second time, after the audit (`docs/EMBC_AUDIT.md`, C1), so that it describes the selector the models used (the top-scoring windows of every recording).
- Revision after the audit (2026-12-27): new sentences by Parth (abstract; Methods sentences on the additional SVM and wavelet experiments, the recordings excluded in the replacement test, the pairing of CNN training and label seeds, and when the heart-rate cutoff was set; Results sentences on retrained shifts, the benefit of retraining after replacement, and frame disagreement by heart-rate group; Discussion and Conclusion changes; Fig. 3 caption). Claude (chat) made wording edits, shortened the Linear sentence and added the hand-corrected label result to the limitations.
- 2026-12-27: Parth replaced the sentences Claude had written (window selection, RF features, Linear in the Discussion, CinC 2016 limitation) with his own; Claude (chat) made small wording edits.
- 2026-12-27, after the second audit (`docs/EMBC_AUDIT_2.md`): new sentences by Parth (abstract, Introduction, Methods, Results, Discussion and Conclusion changes; acknowledgement); Claude (chat) made small wording edits. Figures 2 and 3 redrawn at the IEEE column width with Claude Code (`scripts/paper_embc_figures.py`), same data.
