# Question parsers on the query test set

| Parser | Pass | Concept recall | General word required | Real | Dev | Synthetic | s / question |
|---|---|---|---|---|---|---|---|
| rules | 57/95 | 80% | 24 | 3/4 | 8/11 | 46/80 | 0.001 |
| rules+pairs | 54/95 | 86% | 32 | 3/4 | 8/11 | 43/80 | 0.001 |
| gliner+mesh+english | 79/95 | 92% | 3 | 4/4 | 10/11 | 65/80 | 0.052 |
| gliner+mesh+english+pairs | 86/95 | 96% | 4 | 4/4 | 11/11 | 71/80 | 0.052 |
