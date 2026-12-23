# Question parsers on the query test set

| Parser | Pass | Concept recall | General word required | Real | Dev | Synthetic | s / question |
|---|---|---|---|---|---|---|---|
| gliner | 76/95 | 90% | 1 | 2/4 | 11/11 | 63/80 | 0.052 |
| gliner+mesh | 79/95 | 92% | 3 | 4/4 | 10/11 | 65/80 | 0.052 |
| gliner+scispacy | 79/95 | 92% | 4 | 2/4 | 9/11 | 68/80 | 0.056 |
| combined | 76/95 | 90% | 1 | 2/4 | 11/11 | 63/80 | 0.07 |
held-out | Parser | Pass | Concept recall | General word required | Real | Dev | Synthetic | s / question |
held-out |---|---|---|---|---|---|---|---|
held-out | gliner | 37/40 | 96% | 1 | - | - | - | 0.052 |
held-out | gliner+mesh | 37/40 | 96% | 0 | - | - | - | 0.052 |
held-out | gliner+scispacy | 36/40 | 95% | 1 | - | - | - | 0.056 |
held-out | combined | 37/40 | 96% | 1 | - | - | - | 0.07 |
