## PID contrast: MMI vs BROJA (global pairs)

| pair | mmi_redundancy | broja_redundancy | mmi_unique_i | broja_unique_i | mmi_unique_j | broja_unique_j | mmi_synergy | broja_synergy | mmi_forced_unique_zero | broja_both_unique_positive |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| vis|prox | 2.5977 | 0.2298 | 0.0000 | 1.0132 | 0.1011 | 0.6598 | 0.3417 | 0.0418 | True | True |
| vis|trans | 2.4648 | 1.0370 | 0.1329 | 0.2060 | 0.0000 | 0.1192 | 0.3071 | 0.0308 | True | True |
| vis|sim | 2.5977 | 0.4757 | 0.0000 | 0.7672 | 0.0721 | 0.5742 | 0.2984 | 0.0347 | True | True |
| prox|trans | 2.4648 | 0.3221 | 0.2340 | 0.5675 | 0.0000 | 0.8341 | 0.2490 | 0.0692 | True | True |
| prox|sim | 2.6698 | 0.2576 | 0.0290 | 0.6319 | 0.0000 | 0.7922 | 0.3076 | 0.0811 | True | True |
| trans|sim | 2.4648 | 0.4372 | 0.0000 | 0.7190 | 0.2050 | 0.6127 | 0.2688 | 0.0706 | True | True |


Notes: `mmi_forced_unique_zero` marks pairs where MMI set at least one unique atom to exactly 0. `broja_both_unique_positive` marks pairs where BROJA assigns strictly positive unique information to both families. BROJA atoms come from quantile-binned family PCA scores; MMI atoms come from the predictive-MI pipeline — absolute bit scales are not directly comparable, but the unique-atom pattern is.
