# Third-party notices

Parts of this repository come from, or follow, the work of others. This file names them and keeps their licence texts.
**The licence texts below cover only the code and files in this table that come from those repositories.** They do not cover
the project's own code, for which no licence is given, and they are not a licence for the METR-LA speed data; see "The speed
data" below.

| In this repository | Source | What was used | Licence |
|---|---|---|---|
| `src/models/graph_wavenet.py` | https://github.com/nnzhan/Graph-WaveNet, `model.py` | Port of the model code | MIT, text 1 |
| `asym_adj` and `double_transition` in `src/data.py` | same repository, `util.py` | Rewritten with NumPy, same calculation | MIT, text 1 |
| `masked_mae_torch` in `src/metrics.py` | same repository, `util.py`, and https://github.com/liyaguang/DCRNN, `lib/metrics.py` | Rewritten, same calculation | MIT, texts 1 and 2 |
| `data/adj_METR-LA.pkl` | https://github.com/liyaguang/DCRNN, `data/sensor_graph/adj_mx.pkl` | Unchanged copy | MIT, text 2 |
| `data/METR-LA.h5` | https://github.com/deepkashiwa20/MegaCRN, `METRLA/metr-la.h5` | Unchanged copy | MIT, text 3, for that repository; see below |

**The speed data.** METR-LA was published for research with DCRNN (Li et al., "Diffusion Convolutional Recurrent Neural
Network: Data-Driven Traffic Forecasting", ICLR 2018, https://arxiv.org/abs/1707.01926). We found no separate licence for
the original HDF5 file. A CSV version with the same values is published under the Creative Commons Attribution 4.0
licence (https://creativecommons.org/licenses/by/4.0/): Semin Kwak (EPFL), "PEMS-BAY and METR-LA in csv", Zenodo, 2020,
https://doi.org/10.5281/zenodo.5146275. We did not change the values.

**No code was copied from these.** The data split in `src/data.py` follows the rule of DCRNN's
`generate_training_data.py`. The transformer in `src/models/st_transformer.py` was written from the text and equations of
the STAEformer paper (Liu et al., CIKM 2023, https://arxiv.org/abs/2308.10425); its repository,
https://github.com/XDZhelheim/STAEformer, has no licence file, so its code was not used.

## 1. MIT licence of nnzhan/Graph-WaveNet
```text
Copyright (c) <2019> <Zonghan Wu>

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

## 2. MIT licence of liyaguang/DCRNN
```text
MIT License

Copyright (c) 2017 Yaguang Li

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

## 3. MIT licence of deepkashiwa20/MegaCRN
```text
MIT License

Copyright (c) 2022 deepkashiwa20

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
