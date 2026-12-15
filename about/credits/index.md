# Credits and citing

The PyTorch FNO of this repository is a minimal fork of the [neuraloperator](https://github.com/neuraloperator/neuraloperator) library by Kossaifi, Kovachki, Li et al.; all credit for it goes to its authors. If you publish results made with glacier-ml-fno, cite the neuraloperator papers, the papers of the methods you used, GLACIER for the training data, and this repository with the commit you ran. This page lists them and gives the licenses.

## neuraloperator, the PyTorch FNO

`external/neuraloperator-4d-2.0.0/` is a minimal fork of the upstream library. The changes are recorded in two documents of the fork, [`doc4dImp/Fno4dPlan.md`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/external/neuraloperator-4d-2.0.0/doc4dImp/Fno4dPlan.md) (the implementation plan) and [`doc4dImp/Fno4dImplementation.md`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/external/neuraloperator-4d-2.0.0/doc4dImp/Fno4dImplementation.md) (every change made), and summarized in the [README](https://github.com/glacier-hic/glacier-ml-fno/blob/main/README.md#fork-modifications-to-neuraloperator):

1. **Four-dimensional differentiation and losses.** `FiniteDiff`, `H1Loss` and `LpLoss` extended from 2D/3D to 4D (x, y, ηs, τ).
1. **`min_save_epoch` on `Trainer.train()`.** Both the tracking of the best metric and the checkpoint write are skipped before that epoch, so an early unstable minimum cannot block later saves.

The models added for this problem (`FNOTauEta`, `CausalFNO4D`, `CausalFNO4DTauEta`, `LogLoTauEta`) live in the fork's `neuralop.models`; see [Models](https://glacier-hic.github.io/glacier-ml-fno/models/index.md). The upstream documentation, tutorials and API reference are on the [neuraloperator site](https://neuraloperator.github.io/dev/index.html).

If you use the PyTorch FNO, cite the upstream library papers:

**Library paper** ([arXiv:2412.10354](https://arxiv.org/abs/2412.10354))

```bibtex
@article{kossaifi2025librarylearningneuraloperators,
  author  = {Jean Kossaifi and Nikola Kovachki and Zongyi Li and David Pitt and
             Miguel Liu-Schiaffini and Robert Joseph George and Boris Bonev and
             Kamyar Azizzadenesheli and Julius Berner and Valentin Duruisseaux and
             Anima Anandkumar},
  title   = {A Library for Learning Neural Operators},
  journal = {arXiv preprint arXiv:2412.10354},
  year    = {2025},
}
```

**FNO practical guide** ([arXiv:2512.01421](https://arxiv.org/abs/2512.01421))

```bibtex
@article{duruisseaux2025guide,
  author  = {Valentin Duruisseaux and Jean Kossaifi and Anima Anandkumar},
  title   = {Fourier Neural Operators Explained: A Practical Perspective},
  journal = {arXiv preprint arXiv:2512.01421},
  year    = {2025},
}
```

**Neural operator theory** ([arXiv:2108.08481](https://arxiv.org/abs/2108.08481))

```bibtex
@article{kovachki2023neuraloperator,
  author    = {Nikola Kovachki and Zongyi Li and Burigede Liu and
               Kamyar Azizzadenesheli and Kaushik Bhattacharya and
               Andrew Stuart and Anima Anandkumar},
  title     = {Neural Operator: Learning Maps Between Function Spaces
               with Applications to PDEs},
  journal   = {Journal of Machine Learning Research},
  volume    = {24},
  number    = {1},
  articleno = {89},
  year      = {2023},
}
```

## The methods

| Method                                                        | Reference                                                                                                                                                                                                                              | Used in                                                                             |
| ------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| Fourier neural operator                                       | Z. Li, N. Kovachki, K. Azizzadenesheli, B. Liu, K. Bhattacharya, A. Stuart and A. Anandkumar, *Fourier neural operator for parametric partial differential equations*, ICLR 2021, [arXiv:2010.08895](https://arxiv.org/abs/2010.08895) | every model                                                                         |
| FNO surrogates of MUSIC hydro                                 | D. Stewart and J. Putschke, Phys. Rev. C 113, 014904 (2026), [arXiv:2507.23598](https://arxiv.org/abs/2507.23598); data and trained 2+1D models: [doi:10.5281/zenodo.16647726](https://doi.org/10.5281/zenodo.16647726)                | the approach; the 2+1D models GLACIER's `PyFNOHydro` runs                           |
| LOGLO (local and global branches, high-frequency propagation) | [arXiv:2504.04260](https://arxiv.org/abs/2504.04260)                                                                                                                                                                                   | [`LogLoTauEta`](https://glacier-hic.github.io/glacier-ml-fno/models/loglo/index.md) |

The entry for the FNO hydro paper, as GLACIER's [Publications and citing](https://glacier-hic.github.io/glacier/about/references/) page gives it:

```bibtex
@article{Stewart:FNOhydro,
  author  = {Stewart, David and Putschke, Joern},
  title   = {Fast prediction of the hydrodynamic {QGP} evolution in ultrarelativistic
             heavy-ion collisions using {F}ourier neural operators},
  journal = {Phys. Rev. C},
  volume  = {113},
  number  = {1},
  pages   = {014904},
  year    = {2026},
  doi     = {10.1103/jsh8-6tm7},
  eprint  = {2507.23598},
  archivePrefix = {arXiv}
}
```

For BibTeX entries of the other papers, look up the arXiv number on [INSPIRE-HEP](https://inspirehep.net) or arXiv.

## MLX

`neuralop_mlx` is an independent reimplementation of the FNO and its training infrastructure in [Apple MLX](https://github.com/ml-explore/mlx), written to match the behaviour of the PyTorch stack. It is not a mechanical translation of the upstream source; it follows the fork as closely as possible ([MLX and C++](https://glacier-hic.github.io/glacier-ml-fno/mlx/index.md)).

## The training data

The training files are GLACIER productions: X-SCAPE with MUSIC on the GPU, a 3D Monte Carlo Glauber initial state, and for the jet files PYTHIA 8, MATTER + LBT and the CausalLiquefier. Cite them as GLACIER asks on its [Publications and citing](https://glacier-hic.github.io/glacier/about/references/) page: the GLACIER release you used (by its Zenodo DOI from 1.2.0), the JETSCAPE framework paper ([arXiv:1903.07706](https://arxiv.org/abs/1903.07706)), and the papers of the modules the production ran.

## How to cite glacier-ml-fno

glacier-ml-fno has no paper of its own. Cite:

1. **the release you used**, tagged `glacier-vX.Y.Z` (the first is `glacier-v0.1.0`), from <https://github.com/glacier-hic/glacier-ml-fno>: GitHub's *Cite this repository* gives the entry from [`CITATION.cff`](https://github.com/glacier-hic/glacier-ml-fno/blob/main/CITATION.cff); with the commit if you ran one between releases (the FNO4d code is the tag `fno4d-final`);
1. **the neuraloperator papers** above, if you used the PyTorch FNO;
1. **the method papers** of the models you used, from the table above;
1. **GLACIER and its modules** for the training data.

## Licenses

| Part                                                                  | License                                                                                                                                                         |
| --------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| glacier-ml-fno, everything outside `external/`                        | GNU General Public License v3.0 or later ([LICENSE](https://github.com/glacier-hic/glacier-ml-fno/blob/main/LICENSE))                                           |
| the vendored neuraloperator fork, `external/neuraloperator-4d-2.0.0/` | MIT, Copyright (c) 2023 NeuralOperator developers ([LICENSE](https://github.com/glacier-hic/glacier-ml-fno/blob/main/external/neuraloperator-4d-2.0.0/LICENSE)) |

## Code shared with other repositories

- `glacierfno/h5_inspect.py` is vendored from js-contrib's `utils/h5_inspect.py`.
- `glacierfno/fast_data/` (an MC-Glauber initial state, a Milne finite-volume hydro and a port of the CausalLiquefier) is vendored verbatim the other way, by glacier-contrib's FastHydro.
- `glacierfno/repad_h5.py` was vendored from PyJetscape's `fno_h5_writer.py`; it now forwards to GLACIER's `pyglacier.fno_h5_writer`.
