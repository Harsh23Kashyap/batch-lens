# Batch Lens UI review

Audited 28 November 2026 against UI-SPEC.md. Actual native IAB rendering, interaction and screenshots accompany the code review; private fixtures and images stay outside the public package. The score is a subjective design rubric, separate from scientific results and automated accessibility.

| Pillar | Score | Finding |
|---|---:|---|
| Copywriting | 3/4 | The BF16 amendment, zero right-padding drift and pooling-only ablation are explicit above the methods. “Score” and “singleton anchor” still require some technical context. |
| Visuals | 4/4 | The eight measured length ribbons and final-token notches explain this particular experiment. The paired scatter and mask sandbox use actual recorded values or clearly authored geometry. |
| Color | 4/4 | Selected-row text was repaired; token-pair checks now exceed text/control/plot contrast targets. Circles versus squares distinguish series beyond color. Quiet structural borders remain separate from control boundaries. |
| Typography | 3/4 | Self-hosted Instrument Serif and DM Sans have clear roles. Long numeric labels fit at 200% and 250% phone text after sizing repairs. Large chart regions require horizontal scrolling on narrow screens. |
| Spacing | 3/4 | The asymmetric hero and horizontal reading sections follow the declared 4px rhythm. The editor is a denser shared utility and is visually separate from the research tool. |
| Experience | 3/4 | Loading/error/retry, empty/reset, exact values, export and source cancellation are implemented and exercised. Spoken assistive technology, print and every rich-text submenu remain outside tested coverage. |

Overall: **20/24** after repairs. The initial maximum-text/source/selected-row failures were blockers and were fixed before publication.

## Findings and repairs

1. The first 390px/200% source pane inherited the browser dialog’s default width and missed the shared utility’s required CSS. Back extended to 480.72px and Styles interaction did not produce a verified change. The dialog now fills the viewport, wraps both header groups and visually hides keyboard help while retaining its description. A fresh native check verified the own 21,393-character stylesheet, Back at 229.47px, Shift+Tab→Back, Ctrl+Enter Apply, Cancel removal and working app controls afterward. Later formatting can change the character count; the ownership check remains explicit.
2. At 250% phone text, long primary/anchor numbers widened the page to 424px. Mobile numeric type now uses 28px×scale; the page then measured 390px. The full precision remains in exact tables and JSON rather than being truncated.
3. A generic active-button rule gave the pale selected batch row pale text, producing 1.14:1 contrast. The row now explicitly uses the foreground ink. Its light pair is 11.06:1 and dark pair 9.09:1. The unlabeled-role warning on the static ribbon group was fixed with a named group role.
4. The main control border is now a dedicated token,3.61:1 on light paper and 5.79:1 on dark. Plot opacity increased to 0.8, giving light released/corrected marker contrast 3.98/3.68:1. Corrected markers are squares, released markers circles; exact values remain available without interpreting color.
5. Empty filtering clears the selected-point highlight rather than leaving a stale case emphasized. A real downloaded JSON record was parsed and matched the four saved adapter records and singleton.

## Scope

The owned same-origin fixture dispatches DOM events to check 1,024 measured views and 4,096 displayed adapter scores against frozen JSON; that is separate from native input. Native checks cover the scientific controls, companion selection, filters, finite replay/motion off, authored mask boundaries, theme, source and a real export. The protocol/results are unaffected by these frontend repairs.

Whole-document axe scans use no node exclusions. Phone 200% expanded light/dark/editor/source reports and final desktop checks are recorded in QUALITY.md with incomplete contrast nodes retained. SVG text/short-value backgrounds can require manual judgment even when the underlying palette passes calculation. These checks do not establish universal screen-reader support or a human usability result.

6. The first hosted mobile Lighthouse report found a 0.134 layout shift at the hero heading. The local fallback now matches measured headline advance at 76.025752%, and fixed em bounds avoid a font-dependent ch width. This changes loading geometry without changing the intended loaded font or research results. The subsequent hosted report is recorded in QUALITY.md.
