# Diffused Nitsche vs body-fitted P1: comparison tables

Computed by `tables.py` from the stored per-entry records; accuracy measures re-evaluated from the stored solutions by `recompute_metrics.py`. Recomputed vs stored (`comparison.json`): 282 of 282 compared entries bit-for-bit equal in every checked metric (relative L² with and without rigid removal, rigid share, compliance, outside-octree fraction, Cauchy and von Mises relative L², s₉₅, s₉₉); maximum relative difference 0.0e+00.

### Degrees of freedom at octree depth 7

LaTeX label `tab:si-bf-dofs-d7`.

*Caption.* Degrees of freedom (in thousands) of diffused Nitsche (three per free node of the trimmed octree) and of the three body-fitted P1 meshes (three per vertex) at octree depth 7. Matched DOFs: vertex count targeted at the octree's node count (secant search, closest of up to six trials kept); matched surface: surface edge length h_min; graded: h_min at the surface, coarser inside like the octree. Flags, at the session's h_min: T, wall thinner than 4h_min; G, gaps narrower than h_min on over 1% of the surface; L, a load within 3h_min of a support; S, a support piece below 50h_min² or a partial clamp on a section thinner than 4h_min; blank, unflagged. —, no body-fitted mesh (the input surface self-intersects). Medians over all objects and over the unflagged ones; n, number of values. Details in the SI section “Error comparison with body-fitted FEM”.

|  |  |  | Body-fitted P1 |  |  |
|:---|:---:|---:|---:|---:|---:|
| **Object** | **Flags** | **Diffused Nitsche** | **Matched DOFs** | **Matched surface** | **Graded** |
| a TV remote control |  | 49.4 | 49.5 | 57.0 | 49.0 |
| a USB stick |  | 43.1 | 43.2 | 50.3 | 42.3 |
| an electric toothbrush |  | 17.2 | 17.2 | 11.0 | 17.2 |
| a coffee mug | T | 260 | 260 | 249 | 256 |
| a computer mouse |  | 108 | 108 | 237 | 108 |
| a school chair with a steel frame and a plastic seat | T, S | 83.2 | 59.6 | 33.0 | 82.7 |
| a glass-top dining table | T, S | 73.8 | 72.7 | 53.4 | 71.7 |
| a park bench | T, S | 94.4 | — | — | — |
| a bar stool | S | 86.1 | 84.4 | 46.5 | 83.9 |
| a sofa | S | 132 | 133 | 195 | 130 |
| a teddy bear |  | 116 | 116 | 192 | 116 |
| a wooden rocking horse | T | 98.4 | 96.8 | 63.0 | 95.3 |
| a pogo stick | S | 14.3 | 14.6 | 3.39 | 13.8 |
| a wooden toy train engine | G, L, S | 103 | 104 | 149 | 102 |
| a yo-yo | G | 339 | 365 | 761 | 337 |
| a jelly dessert |  | 200 | 202 | 609 | 200 |
| a loaf of bread |  | 235 | 238 | 843 | 247 |
| a hamburger | G | 237 | 238 | 837 | 248 |
| a layered birthday cake |  | 196 | 197 | 570 | 195 |
| a slice of watermelon |  | 113 | 113 | 245 | 113 |
| a giraffe | S | 36.4 | 35.3 | 23.9 | 35.1 |
| an elephant | S | 95.8 | 96.7 | 127 | 95.4 |
| a rhinoceros | S | 79.1 | 79.8 | 114 | 78.5 |
| a horse | S | 86.1 | 85.9 | 95.8 | 85.3 |
| a crocodile | S | 40.3 | 39.6 | 33.7 | 38.6 |
| a car suspension control arm with rubber bushings |  | 82.1 | 81.7 | 76.9 | 80.1 |
| a truck leaf spring |  | 16.0 | 16.0 | 7.00 | 15.2 |
| a car wheel with its rubber tyre | G | 308 | 279 | 708 | 318 |
| a car brake disc | S | 184 | — | — | — |
| a crankshaft | G | 65.3 | 64.8 | 68.9 | 64.6 |
| a road roller with a steel drum and rubber tyres | T, G, S | 101 | 101 | 64.1 | 101 |
| a jackhammer | S | 21.9 | 21.3 | 12.7 | 21.4 |
| an industrial robot arm | G | 90.3 | 91.0 | 97.8 | 87.1 |
| an adjustable wrench | T, S | 18.7 | 18.4 | 8.36 | 18.6 |
| a claw hammer |  | 27.7 | 27.2 | 18.4 | 27.2 |
| a dental crown |  | 357 | 368 | 1300 | 365 |
| a knee implant | G | 291 | 296 | 654 | 287 |
| a walking cane with a rubber tip | T, L, S | 8.27 | 8.42 | 1.99 | 8.09 |
| a human femur |  | 36.6 | 35.7 | 28.4 | 35.5 |
| a lumbar vertebra |  | 99.6 | 99.7 | 142 | 99.6 |
| a skyscraper | L | 52.8 | 53.3 | 80.8 | 52.1 |
| a thatched stone cottage | L | 219 | 221 | 720 | 218 |
| a lighthouse |  | 99.7 | 91.0 | 160 | 97.0 |
| an igloo |  | 245 | 245 | 292 | 244 |
| a log cabin | L | 264 | 270 | 814 | 263 |
| the Leaning Tower of Pisa | T, G, S | 86.0 | 182 | 228 | 127 |
| the Pantheon | L | 206 | 207 | 256 | 206 |
| Himeji Castle | G | 313 | — | — | — |
| a natural stone arch | G | 193 | 196 | 353 | 192 |
| the Taj Mahal |  | 209 | 213 | 422 | 207 |
| *Median (all objects)* |  | 99.0 | 96.8 | 127 | 97.0 |
| *n* |  | 50 | 47 | 47 | 47 |
| *Median (unflagged)* |  | 104 | 104 | 176 | 104 |
| *n* |  | 18 | 18 | 18 | 18 |

### Discrepancy at octree depth 7

LaTeX label `tab:si-bf-accuracy-d7`.

*Caption.* Discrepancy of diffused Nitsche from each body-fitted P1 solution at octree depth 7. η_rig and η_rig^H¹: relative L² and H¹ norms of the displacement difference after removing its best-fit rigid motion (in %); ℓ_N/ℓ_P1: compliance ratio (below 1: Nitsche stiffer); s₉₅, s₉₉: Nitsche-to-P1 ratios of the 95th and 99th percentiles of the von Mises stress. Flags, at the session's h_min: T, wall thinner than 4h_min; G, gaps narrower than h_min on over 1% of the surface; L, a load within 3h_min of a support; S, a support piece below 50h_min² or a partial clamp on a section thinner than 4h_min; blank, unflagged. Rows in bold (gray in the PDF and xlsx): η_rig above 10% against at least one mesh. —, no body-fitted mesh (the input surface self-intersects). Medians over all objects and over the unflagged ones; n, number of values. Details in the SI section “Error comparison with body-fitted FEM”.

|  |  | Matched DOFs |  |  |  |  | Matched surface |  |  |  |  | Graded |  |  |  |  |
|:---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Object** | **Flags** | **η_rig (%)** | **η_rig^H¹ (%)** | **ℓ_N/ℓ_P1** | **s₉₅** | **s₉₉** | **η_rig (%)** | **η_rig^H¹ (%)** | **ℓ_N/ℓ_P1** | **s₉₅** | **s₉₉** | **η_rig (%)** | **η_rig^H¹ (%)** | **ℓ_N/ℓ_P1** | **s₉₅** | **s₉₉** |
| a TV remote control |  | 3.7 | 7.0 | 0.909 | 0.924 | 0.893 | 2.9 | 5.8 | 0.935 | 0.942 | 0.910 | 2.8 | 5.7 | 0.937 | 0.943 | 0.913 |
| a USB stick |  | 1.4 | 4.4 | 0.871 | 0.886 | 0.841 | 1.1 | 3.8 | 0.886 | 0.904 | 0.847 | 1.0 | 3.6 | 0.886 | 0.907 | 0.851 |
| **an electric toothbrush** |  | 15 | 22 | 0.774 | 0.828 | 0.755 | 8.3 | 12 | 0.877 | 0.858 | 0.823 | 12 | 17 | 0.824 | 0.826 | 0.762 |
| a coffee mug | T | 4.7 | 10 | 0.869 | 0.885 | 0.842 | 4.6 | 10 | 0.872 | 0.887 | 0.840 | 4.8 | 10 | 0.868 | 0.884 | 0.837 |
| a computer mouse |  | 7.0 | 21 | 0.935 | 0.972 | 0.937 | 6.4 | 21 | 0.945 | 0.974 | 0.933 | 6.1 | 21 | 0.949 | 0.977 | 0.932 |
| **a school chair with a steel frame and a plastic seat** | T, S | 34 | 46 | 0.546 | 0.619 | 0.545 | 31 | 42 | 0.600 | 0.650 | 0.548 | 35 | 47 | 0.534 | 0.605 | 0.515 |
| **a glass-top dining table** | T, S | 16 | 28 | 0.853 | 0.893 | 0.954 | 12 | 21 | 0.908 | 0.941 | 1.004 | 15 | 26 | 0.871 | 0.909 | 0.970 |
| a park bench | T, S | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| **a bar stool** | S | 15 | 30 | 0.862 | 0.911 | 0.818 | 12 | 27 | 0.865 | 0.900 | 0.831 | 15 | 31 | 0.845 | 0.888 | 0.803 |
| a sofa | S | 1.9 | 9.2 | 0.932 | 0.909 | 0.910 | 2.1 | 9.7 | 0.940 | 0.904 | 0.918 | 2.0 | 9.6 | 0.942 | 0.911 | 0.915 |
| a teddy bear |  | 1.5 | 4.2 | 0.831 | 0.879 | 0.893 | 1.6 | 4.3 | 0.837 | 0.927 | 0.877 | 1.6 | 4.3 | 0.839 | 0.928 | 0.876 |
| **a wooden rocking horse** | T | 9.3 | 16 | 0.855 | 0.880 | 0.887 | 8.9 | 15 | 0.857 | 0.887 | 0.881 | 10 | 17 | 0.840 | 0.875 | 0.870 |
| **a pogo stick** | S | 20 | 71 | 0.864 | 0.782 | 1.068 | 9.5 | 35 | 0.882 | 0.766 | 1.017 | 9.1 | 35 | 0.846 | 0.732 | 1.014 |
| a wooden toy train engine | G, L, S | 8.4 | 42 | 0.883 | 0.950 | 0.823 | 8.4 | 42 | 0.886 | 0.952 | 0.822 | 8.0 | 42 | 0.886 | 0.949 | 0.825 |
| **a yo-yo** | G | 21 | 61 | 0.462 | 0.677 | 0.569 | 21 | 62 | 0.454 | 0.669 | 0.554 | 21 | 61 | 0.458 | 0.672 | 0.563 |
| a jelly dessert |  | 2.7 | 23 | 0.957 | 0.958 | 0.963 | 3.2 | 22 | 0.963 | 0.948 | 0.960 | 2.6 | 23 | 0.969 | 0.962 | 0.974 |
| a loaf of bread |  | 4.8 | 23 | 0.886 | 0.924 | 0.863 | 4.5 | 23 | 0.902 | 0.938 | 0.877 | 4.2 | 23 | 0.907 | 0.944 | 0.879 |
| a hamburger | G | 7.1 | 23 | 0.911 | 0.937 | 0.859 | 7.6 | 24 | 0.908 | 0.927 | 0.843 | 5.8 | 24 | 0.930 | 0.944 | 0.869 |
| a layered birthday cake |  | 3.0 | 19 | 0.976 | 0.969 | 0.979 | 2.8 | 20 | 0.985 | 0.961 | 0.978 | 2.4 | 21 | 0.989 | 0.962 | 0.977 |
| a slice of watermelon |  | 3.9 | 20 | 0.921 | 0.948 | 0.898 | 3.7 | 20 | 0.926 | 0.949 | 0.886 | 3.4 | 20 | 0.932 | 0.953 | 0.888 |
| a giraffe | S | 2.7 | 7.5 | 1.016 | 0.946 | 1.181 | 2.1 | 6.1 | 1.031 | 0.939 | 1.146 | 2.5 | 7.1 | 1.019 | 0.932 | 1.152 |
| an elephant | S | 1.1 | 4.0 | 0.980 | 0.971 | 0.982 | 1.2 | 4.2 | 0.984 | 0.979 | 0.984 | 1.2 | 4.3 | 0.984 | 0.978 | 0.983 |
| a rhinoceros | S | 2.2 | 8.3 | 0.945 | 0.940 | 0.976 | 2.3 | 8.4 | 0.952 | 0.947 | 0.976 | 2.3 | 8.4 | 0.954 | 0.954 | 0.977 |
| **a horse** | S | 28 | 62 | 0.861 | 0.915 | 0.942 | 27 | 59 | 0.859 | 0.909 | 0.942 | 27 | 59 | 0.848 | 0.910 | 0.942 |
| a crocodile | S | 8.0 | 16 | 0.635 | 0.760 | 0.602 | 7.9 | 16 | 0.637 | 0.748 | 0.598 | 8.1 | 17 | 0.627 | 0.742 | 0.609 |
| a car suspension control arm with rubber bushings |  | 7.5 | 23 | 0.913 | 0.934 | 0.937 | 4.6 | 16 | 0.893 | 0.916 | 0.909 | 4.6 | 16 | 0.892 | 0.915 | 0.908 |
| **a truck leaf spring** |  | 24 | 37 | 0.710 | 0.693 | 0.642 | 17 | 27 | 0.793 | 0.742 | 0.727 | 22 | 33 | 0.736 | 0.689 | 0.672 |
| a car wheel with its rubber tyre | G | 7.4 | 16 | 0.822 | 0.901 | 0.817 | 8.3 | 18 | 0.799 | 0.882 | 0.795 | 7.7 | 17 | 0.816 | 0.897 | 0.811 |
| a car brake disc | S | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| **a crankshaft** | G | 12 | 31 | 0.467 | 0.510 | 0.445 | 12 | 30 | 0.493 | 0.531 | 0.475 | 12 | 30 | 0.492 | 0.531 | 0.469 |
| **a road roller with a steel drum and rubber tyres** | T, G, S | 51 | 57 | 0.373 | 0.551 | 0.808 | 47 | 54 | 0.400 | 0.571 | 0.840 | 49 | 55 | 0.385 | 0.559 | 0.824 |
| **a jackhammer** | S | 6.6 | 24 | 0.548 | 0.857 | 0.540 | 11 | 32 | 0.605 | 0.821 | 0.543 | 13 | 37 | 0.550 | 0.815 | 0.494 |
| **an industrial robot arm** | G | 23 | 54 | 0.424 | 0.649 | 0.573 | 23 | 54 | 0.417 | 0.640 | 0.564 | 23 | 54 | 0.418 | 0.641 | 0.565 |
| an adjustable wrench | T, S | 2.3 | 7.6 | 1.082 | 1.104 | 1.100 | 2.6 | 8.8 | 1.094 | 1.112 | 1.105 | 2.5 | 8.8 | 1.084 | 1.111 | 1.086 |
| a claw hammer |  | 1.6 | 5.9 | 0.879 | 0.874 | 0.869 | 1.8 | 6.5 | 0.872 | 0.866 | 0.855 | 2.0 | 7.1 | 0.862 | 0.860 | 0.844 |
| a dental crown |  | 7.2 | 24 | 0.941 | 0.866 | 0.811 | 7.7 | 25 | 0.945 | 0.860 | 0.807 | 7.5 | 25 | 0.946 | 0.864 | 0.809 |
| **a knee implant** | G | 80 | 99 | 0.403 | 0.437 | 0.340 | 80 | 99 | 0.398 | 0.432 | 0.337 | 80 | 99 | 0.406 | 0.438 | 0.341 |
| **a walking cane with a rubber tip** | T, L, S | 24 | 39 | 0.921 | 0.807 | 0.741 | 18 | 30 | 0.938 | 0.862 | 0.742 | 21 | 35 | 0.925 | 0.837 | 0.703 |
| a human femur |  | 0.64 | 2.2 | 0.974 | 0.973 | 0.963 | 1.2 | 3.2 | 0.956 | 0.955 | 0.953 | 1.4 | 3.7 | 0.948 | 0.941 | 0.936 |
| a lumbar vertebra |  | 6.9 | 23 | 0.934 | 0.898 | 0.886 | 6.7 | 23 | 0.946 | 0.902 | 0.889 | 6.6 | 23 | 0.945 | 0.903 | 0.890 |
| a skyscraper | L | 0.34 | 0.36 | 0.993 | 0.979 | 0.977 | 0.34 | 0.37 | 1.004 | 0.980 | 0.983 | 0.32 | 0.35 | 1.003 | 0.980 | 0.983 |
| a thatched stone cottage | L | 0.73 | 4.9 | 0.983 | 0.995 | 1.006 | 0.62 | 5.3 | 1.012 | 0.990 | 0.987 | 0.59 | 5.4 | 1.009 | 0.992 | 0.992 |
| a lighthouse |  | 1.4 | 2.2 | 0.985 | 0.989 | 0.980 | 1.8 | 2.6 | 0.995 | 0.988 | 0.986 | 1.8 | 2.6 | 0.995 | 0.988 | 0.988 |
| an igloo |  | 2.5 | 9.1 | 0.985 | 0.965 | 0.949 | 2.5 | 9.3 | 0.988 | 0.964 | 0.948 | 2.5 | 9.3 | 0.987 | 0.964 | 0.949 |
| a log cabin | L | 2.3 | 12 | 0.916 | 0.942 | 0.886 | 2.9 | 15 | 0.909 | 0.938 | 0.883 | 2.7 | 14 | 0.913 | 0.944 | 0.883 |
| the Leaning Tower of Pisa | T, G, S | 4.4 | 4.9 | 0.946 | 0.958 | 0.962 | 4.3 | 4.9 | 0.942 | 0.952 | 0.959 | 4.3 | 4.8 | 0.968 | 1.010 | 0.977 |
| the Pantheon | L | 2.3 | 2.5 | 0.998 | 0.981 | 0.937 | 2.3 | 2.5 | 1.002 | 0.978 | 0.951 | 2.2 | 2.4 | 1.001 | 0.978 | 0.944 |
| Himeji Castle | G | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| a natural stone arch | G | 9.0 | 11 | 0.686 | 0.797 | 0.701 | 9.1 | 11 | 0.685 | 0.796 | 0.692 | 9.0 | 11 | 0.688 | 0.798 | 0.694 |
| the Taj Mahal |  | 2.1 | 2.4 | 0.976 | 0.978 | 0.972 | 1.8 | 2.2 | 1.029 | 0.981 | 0.970 | 1.6 | 2.0 | 1.013 | 0.985 | 0.964 |
| *Median (all objects)* |  | 6.6 | 19 | 0.909 | 0.911 | 0.887 | 4.6 | 16 | 0.908 | 0.916 | 0.883 | 4.8 | 17 | 0.907 | 0.911 | 0.883 |
| *n* |  | 47 | 47 | 47 | 47 | 47 | 47 | 47 | 47 | 47 | 47 | 47 | 47 | 47 | 47 | 47 |
| *Median (unflagged)* |  | 3.4 | 20 | 0.927 | 0.929 | 0.896 | 3.0 | 14 | 0.940 | 0.940 | 0.899 | 2.7 | 17 | 0.941 | 0.942 | 0.899 |
| *n* |  | 18 | 18 | 18 | 18 | 18 | 18 | 18 | 18 | 18 | 18 | 18 | 18 | 18 | 18 | 18 |

### Computational cost at octree depth 7

LaTeX label `tab:si-bf-cost-d7`.

*Caption.* Computational cost at octree depth 7: retries and wall-clock times in seconds (GPU, after a warm-up) of the successful attempt; in parentheses, the total over all attempts where failed attempts add more than 0.5%. Solver retries: attempts after the first; mesh retries: failed TetGen calls plus rejected remeshes of the surface the kept mesh was built from (rejections inside unkept size-search trials not counted). Prep.: preparation (Nitsche: boundary conditions, SDF, octree, trimming, solver setup; P1: surface resizing, TetGen, boundary mapping, solver setup). Solve: Newton iteration to relative residual 10⁻⁶; to 10⁻²: the same solve until it first reaches 10⁻². Superscripts: <sup>C</sup>, CPU solve; <sup>R</sup>, reduced GPU solver; both not comparable with GPU times. Flags, at the session's h_min: T, wall thinner than 4h_min; G, gaps narrower than h_min on over 1% of the surface; L, a load within 3h_min of a support; S, a support piece below 50h_min² or a partial clamp on a section thinner than 4h_min; blank, unflagged. —, no body-fitted mesh (the input surface self-intersects). Medians over all objects and over the unflagged ones; n, number of values. Time medians are of successful attempts. Details in the SI section “Error comparison with body-fitted FEM”.

|  |  | Diffused Nitsche |  |  |  | Matched DOFs |  |  |  |  | Matched surface |  |  |  |  | Graded |  |  |  |  |
|:---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Object** | **Flags** | **Solver retries** | **Prep. (s)** | **Solve (s)** | **To 10⁻² (s)** | **Mesh retries** | **Solver retries** | **Prep. (s)** | **Solve (s)** | **To 10⁻² (s)** | **Mesh retries** | **Solver retries** | **Prep. (s)** | **Solve (s)** | **To 10⁻² (s)** | **Mesh retries** | **Solver retries** | **Prep. (s)** | **Solve (s)** | **To 10⁻² (s)** |
| a TV remote control |  | 0 | 0.144 | 0.130 | 0.130 | 0 | 0 | 4.52 | 0.531 | 0.531 | 0 | 0 | 4.54 | 0.559 | 0.559 | 0 | 0 | 4.61 | 0.535 | 0.535 |
| a USB stick |  | 0 | 0.180 | 0.161 | 0.135 | 0 | 0 | 4.14 | 0.723 | 0.544 | 0 | 0 | 4.29 | 0.774 | 0.585 | 0 | 0 | 4.39 | 0.715 | 0.535 |
| an electric toothbrush |  | 0 | 0.153 | 0.206 | 0.186 | 0 | 0 | 3.53 | 1.54 | 1.54 | 0 | 0 | 3.45 | 1.04 | 0.907 | 0 | 0 | 3.69 | 1.26 | 1.13 |
| a coffee mug | T | 0 | 0.320 | 0.475 | 0.316 | 0 | 0 | 14.7 | 2.32 | 1.27 | 0 | 0 | 14.1 | 2.21 | 1.22 | 0 | 0 | 16.2 | 2.30 | 1.26 |
| a computer mouse |  | 0 | 0.205 | 0.171 | 0.133 | 0 | 0 | 6.49 | 0.482 | 0.356 | 0 | 0 | 11.1 | 0.776 | 0.579 | 0 | 0 | 7.11 | 0.480 | 0.356 |
| a school chair with a steel frame and a plastic seat | T, S | 0 | 0.181 | 0.516 | 0.378 | 0 | 1 | 6.43 | 2.14 (3.32) | 1.08 | 0 | 1 | 5.67 | 1.36 (2.40) | 0.886 | 0 | 1 | 9.33 | 2.64 (3.99) | 1.33 |
| a glass-top dining table | T, S | 0 | 0.185 | 0.193 | 0.193 | 0 | 0 | 8.02 | 1.18 | 1.18 | 0 | 0 | 6.73 | 0.944 | 0.944 | 0 | 0 | 8.29 | 1.13 | 1.13 |
| a park bench | T, S | 0 | 0.197 | 0.538 | 0.392 | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| a bar stool | S | 0 | 0.194 | 0.350 | 0.350 | 0 | 1 | 6.41 | 1.64 (2.96) | 1.64 | 0 | 1 | 5.25 | 1.24 (2.37) | 1.24 | 0 | 1 | 7.60 | 1.65 (2.98) | 1.65 |
| a sofa | S | 0 | 0.216 | 0.300 | 0.213 | 0 | 0 | 7.73 | 1.06 | 0.683 | 0 | 0 | 9.96 | 1.38 | 0.911 | 0 | 0 | 8.56 | 1.03 | 0.671 |
| a teddy bear |  | 0 | 0.270 | 0.468 | 0.380 | 0 | 0 | 7.33 | 1.65 | 1.65 | 0 | 0 | 9.69 | 2.47 | 2.47 | 0 | 0 | 8.10 | 1.70 | 1.70 |
| a wooden rocking horse | T | 0 | 0.183 | 0.271 | 0.271 | 0 | 0 | 6.76 | 1.19 | 1.19 | 0 | 0 | 5.95 | 0.894 | 0.894 | 0 | 0 | 7.90 | 1.21 | 1.21 |
| a pogo stick | S | 0 | 0.187 | 0.139 | 0.113 | 0 | 0 | 3.60 | 0.718 | 0.718 | 0 | 0 | 3.46 | 0.512 | 0.512 | 0 | 0 | 3.83 | 0.708 | 0.708 |
| a wooden toy train engine | G, L, S | 0 | 0.220 | 0.209 | 0.153 | 0 | 0 | 6.87 | 0.695 | 0.493 | 0 | 0 | 8.36 | 0.825 | 0.592 | 0 | 0 | 7.32 | 0.671 | 0.473 |
| a yo-yo | G | 0 | 0.369 | 0.471 | 0.328 | 1 | 0 | 30.4 | 2.29 | 1.46 | 0 | 0 | 34.7 | 5.07 | 3.16 | 0 | 0 | 19.3 | 2.10 | 1.34 |
| a jelly dessert |  | 0 | 0.543 | 0.465 | 0.383 | 0 | 0 | 12.3 | 2.18 | 1.86 | 0 | 0 | 47.1 | 6.45 | 5.65 | 0 | 0 | 52.4 | 1.21 | 1.01 |
| a loaf of bread |  | 0 | 0.358 | 1.49 | 0.147 | 0 | 0 | 13.1 | 5.73 | 0.906 | 0 | 0 | 35.1 | 19.7 | 2.75 | 0 | 0 | 15.1 | 5.62 | 0.845 |
| a hamburger | G | 0 | 0.414 | 1.53 | 0.171 | 0 | 0 | 12.6 | 5.39 | 0.822 | 0 | 0 | 34.5 | 20.3 | 2.57 | 0 | 0 | 15.0 | 5.54 | 0.827 |
| a layered birthday cake |  | 0 | 0.355 | 0.345 | 0.278 | 0 | 0 | 19.0 | 2.90 | 2.19 | 0 | 0 | 43.2 | 3.39 | 2.34 | 0 | 0 | 32.4 | 1.16 | 0.878 |
| a slice of watermelon |  | 0 | 0.216 | 0.201 | 0.158 | 0 | 0 | 6.97 | 0.674 | 0.402 | 0 | 0 | 11.7 | 1.24 | 0.711 | 0 | 0 | 7.85 | 0.674 | 0.409 |
| a giraffe | S | 0 | 0.135 | 0.199 | 0.159 | 0 | 0 | 4.21 | 1.07 | 1.07 | 0 | 0 | 4.01 | 0.926 | 0.926 | 0 | 0 | 4.58 | 1.07 | 1.07 |
| an elephant | S | 0 | 0.171 | 0.221 | 0.157 | 0 | 0 | 6.49 | 0.989 | 0.579 | 0 | 0 | 7.48 | 1.23 | 0.715 | 0 | 0 | 7.14 | 1.02 | 0.605 |
| a rhinoceros | S | 0 | 0.163 | 0.176 | 0.135 | 0 | 0 | 5.53 | 0.790 | 0.503 | 0 | 0 | 6.62 | 0.950 | 0.612 | 0 | 0 | 6.04 | 0.786 | 0.509 |
| a horse | S | 0 | 0.176 | 0.431 | 0.313 | 0 | 0 | 5.89 | 2.14 | 1.48 | 0 | 0 | 6.20 | 2.27 | 1.57 | 0 | 0 | 6.73 | 2.22 | 1.56 |
| a crocodile | S | 0 | 0.369 | 0.306 | 0.306 | 0 | 0 | 16.9 | 1.78 | 1.28 | 0 | 0 | 4.91 | 1.35 | 0.980 | 0 | 0 | 6.73 | 2.68 | 1.87 |
| a car suspension control arm with rubber bushings |  | 0 | 1.19 | 0.207 | 0.168 | 0 | 0 | 6.19 | 1.34 | 0.985 | 0 | 0 | 5.89 | 1.15 | 0.859 | 0 | 0 | 7.34 | 1.26 | 0.925 |
| a truck leaf spring |  | 0 | 0.140 | 0.120 | 0.0999 | 0 | 0 | 3.57 | 0.995 | 0.806 | 0 | 0 | 3.45 | 0.740 | 0.428 | 0 | 0 | 3.76 | 0.932 | 0.757 |
| a car wheel with its rubber tyre | G | 0 | 1.03 | 0.583 | 0.379 | 0 | 0 | 12.5 | 2.25 | 1.26 | 0 | 0 | 23.4 | 5.99 | 3.32 | 0 | 0 | 12.9 | 2.60 | 1.45 |
| a car brake disc | S | 0 | 0.256 | 0.294 | 0.206 | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| a crankshaft | G | 0 | 0.183 | 0.147 | 0.147 | 0 | 0 | 5.55 | 0.668 | 0.668 | 0 | 0 | 5.63 | 0.682 | 0.682 | 0 | 0 | 5.85 | 0.686 | 0.686 |
| a road roller with a steel drum and rubber tyres | T, G, S | 0 | 0.205 | 0.304 | 0.201 | 0 | 0 | 8.21 | 1.59 | 1.59 | 0 | 0 | 7.09 | 1.03 | 0.651 | 0 | 0 | 9.72 | 1.41 | 1.41 |
| a jackhammer | S | 0 | 0.146 | 0.225 | 0.149 | 0 | 0 | 3.80 | 1.05 | 0.777 | 0 | 0 | 3.70 | 0.853 | 0.612 | 0 | 0 | 4.15 | 1.15 | 0.828 |
| an industrial robot arm | G | 0 | 0.189 | 0.230 | 0.182 | 0 | 0 | 6.73 | 0.992 | 0.992 | 0 | 0 | 6.91 | 1.06 | 1.06 | 0 | 0 | 7.66 | 0.955 | 0.955 |
| an adjustable wrench | T, S | 0 | 0.138 | 0.121 | 0.100 | 0 | 0 | 3.77 | 0.902 | 0.657 | 0 | 0 | 3.55 | 0.647 | 0.484 | 0 | 0 | 3.86 | 0.848 | 0.628 |
| a claw hammer |  | 0 | 0.211 | 0.196 | 0.137 | 0 | 0 | 3.82 | 0.818 | 0.595 | 0 | 0 | 3.64 | 0.743 | 0.552 | 0 | 0 | 4.07 | 0.808 | 0.584 |
| a dental crown |  | 0 | 0.289 | 0.366 | 0.262 | 0 | 0 | 15.6 | 1.26 | 0.894 | 0 | 0 | 46.1 | 4.39 | 2.98 | 0 | 0 | 14.9 | 1.21 | 0.846 |
| a knee implant | G | 0 | 0.265 | 0.409 | 0.269 | 0 | 0 | 14.0 | 2.17 | 1.32 | 0 | 0 | 23.0 | 4.91 | 2.93 | 0 | 0 | 11.8 | 2.01 | 1.22 |
| a walking cane with a rubber tip | T, L, S | 0 | 0.125 | 0.112 | 0.0950 | 0 | 0 | 3.36 | 0.669 | 0.494 | 0 | 0 | 3.37 | 0.490 | 0.367 | 0 | 0 | 3.55 | 0.668 | 0.495 |
| a human femur |  | 0 | 0.163 | 0.185 | 0.133 | 0 | 0 | 4.16 | 0.972 | 0.614 | 0 | 0 | 4.06 | 0.970 | 0.608 | 0 | 0 | 4.47 | 1.05 | 0.630 |
| a lumbar vertebra |  | 0 | 0.200 | 0.194 | 0.144 | 0 | 0 | 6.63 | 0.748 | 0.493 | 0 | 0 | 7.94 | 0.853 | 0.529 | 0 | 0 | 7.79 | 0.726 | 0.466 |
| a skyscraper | L | 0 | 0.190 | 0.132 | 0.107 | 0 | 0 | 4.47 | 0.551 | 0.369 | 0 | 0 | 5.22 | 0.635 | 0.425 | 0 | 0 | 4.86 | 0.525 | 0.356 |
| a thatched stone cottage | L | 0 | 0.274 | 0.252 | 0.193 | 0 | 0 | 11.6 | 1.03 | 0.598 | 0 | 0 | 30.0 | 3.12 | 1.75 | 0 | 0 | 12.8 | 0.588 | 0.588 |
| a lighthouse |  | 0 | 0.202 | 0.184 | 0.138 | 0 | 0 | 7.06 | 0.736 | 0.489 | 0 | 0 | 9.47 | 1.04 | 0.711 | 0 | 0 | 8.04 | 0.771 | 0.524 |
| an igloo |  | 0 | 0.391 | 0.281 | 0.209 | 0 | 0 | 11.9 | 0.948 | 0.678 | 0 | 0 | 13.8 | 1.09 | 0.771 | 0 | 0 | 13.8 | 0.928 | 0.660 |
| a log cabin | L | 0 | 0.303 | 0.304 | 0.224 | 0 | 0 | 14.5 | 1.10 | 0.807 | 0 | 0 | 34.3 | 3.33 | 2.38 | 0 | 0 | 16.0 | 1.14 | 0.795 |
| the Leaning Tower of Pisa | T, G, S | 0 | 0.202 | 0.219 | 0.153 | 2 | 1 | 21.4 | 4.67 (6.52) | 3.01 | 2 | 1 | 24.1 | 3.87 (5.96) | 1.31 | 8 | 1 | 21.5 (47.9) | 2.91 (4.47) | 1.87 |
| the Pantheon | L | 0 | 0.309 | 0.281 | 0.205 | 0 | 0 | 11.2 | 0.860 | 0.625 | 0 | 0 | 12.7 | 1.04 | 0.748 | 0 | 0 | 12.2 | 0.854 | 0.619 |
| Himeji Castle | G | 0 | 0.338 | 0.375 | 0.262 | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| a natural stone arch | G | 0 | 0.305 | 0.301 | 0.226 | 0 | 0 | 17.9 | 2.28 | 1.77 | 0 | 0 | 40.1 | 1.73 | 1.15 | 0 | 0 | 32.8 | 0.981 | 0.678 |
| the Taj Mahal |  | 0 | 0.808 | 0.557 | 0.439 | 0 | 0 | 12.6 | 2.25 | 1.34 | 0 | 0 | 33.5 | 5.57 | 3.18 | 0 | 0 | 52.9 | 1.35 | 0.803 |
| *Median (all objects)* |  | 0 | 0.205 | 0.262 | 0.190 | 0 | 0 | 6.87 | 1.07 | 0.822 | 0 | 0 | 7.48 | 1.09 | 0.894 | 0 | 0 | 7.85 | 1.07 | 0.803 |
| *n* |  | 50 | 50 | 50 | 50 | 47 | 47 | 47 | 47 | 47 | 47 | 47 | 47 | 47 | 47 | 47 | 47 | 47 | 47 | 47 |
| *Median (unflagged)* |  | 0 | 0.214 | 0.203 | 0.152 | 0 | 0 | 6.80 | 0.983 | 0.742 | 0 | 0 | 9.58 | 1.07 | 0.741 | 0 | 0 | 7.82 | 0.989 | 0.708 |
| *n* |  | 18 | 18 | 18 | 18 | 18 | 18 | 18 | 18 | 18 | 18 | 18 | 18 | 18 | 18 | 18 | 18 | 18 | 18 | 18 |

### Degrees of freedom at octree depth 8

LaTeX label `tab:si-bf-dofs-d8`.

*Caption.* Degrees of freedom (in thousands) of diffused Nitsche (three per free node of the trimmed octree) and of the three body-fitted P1 meshes (three per vertex) at octree depth 8. Matched DOFs: vertex count targeted at the octree's node count (secant search, closest of up to six trials kept); matched surface: surface edge length h_min; graded: h_min at the surface, coarser inside like the octree. Flags, at the session's h_min: T, wall thinner than 4h_min; G, gaps narrower than h_min on over 1% of the surface; L, a load within 3h_min of a support; S, a support piece below 50h_min² or a partial clamp on a section thinner than 4h_min; blank, unflagged. —, no body-fitted mesh (the input surface self-intersects). Medians over all objects and over the unflagged ones; n, number of values. Details in the SI section “Error comparison with body-fitted FEM”.

|  |  |  | Body-fitted P1 |  |  |
|:---|:---:|---:|---:|---:|---:|
| **Object** | **Flags** | **Diffused Nitsche** | **Matched DOFs** | **Matched surface** | **Graded** |
| a TV remote control |  | 209 | 210 | 443 | 208 |
| a USB stick |  | 193 | 193 | 378 | 193 |
| an electric toothbrush |  | 66.7 | 68.1 | 74.3 | 65.5 |
| a coffee mug | T | 1260 | 1270 | 1970 | 1250 |
| a computer mouse |  | 445 | 447 | 1890 | 443 |
| a school chair with a steel frame and a plastic seat | T, S | 336 | 344 | 453 | 335 |
| a glass-top dining table | T, S | 293 | 217 | 193 | 293 |
| a park bench | T, S | 400 | — | — | — |
| a bar stool | S | 353 | 351 | 348 | 350 |
| a sofa | S | 544 | 568 | 1510 | 542 |
| a teddy bear |  | 486 | 451 | 1550 | 483 |
| a wooden rocking horse | T | 412 | 423 | 476 | 408 |
| a pogo stick | S | 48.0 | 47.0 | 30.6 | 46.6 |
| a wooden toy train engine | G, L, S | 438 | 454 | 1700 | 455 |
| a yo-yo | G | 1560 | 1510 | 4490 | 1550 |
| a jelly dessert |  | 831 | 829 | 4890 | 826 |
| a loaf of bread |  | 983 | 984 | 6730 | 980 |
| a hamburger | G | 1000 | 1000 | 6690 | 997 |
| a layered birthday cake |  | 842 | 847 | 4520 | 841 |
| a slice of watermelon |  | 473 | 461 | 2000 | 477 |
| a giraffe | S | 145 | 152 | 181 | 141 |
| an elephant | S | 404 | 412 | 1010 | 399 |
| a rhinoceros | S | 333 | 351 | 904 | 330 |
| a horse | S | 354 | 359 | 761 | 349 |
| a crocodile | S | 169 | 170 | 244 | 167 |
| a car suspension control arm with rubber bushings |  | 353 | 358 | 588 | 350 |
| a truck leaf spring |  | 58.0 | 56.8 | 54.3 | 57.6 |
| a car wheel with its rubber tyre | G | 1410 | 1460 | 3580 | 1390 |
| a car brake disc | S | 912 | — | — | — |
| a crankshaft | G | 299 | 309 | 552 | 296 |
| a road roller with a steel drum and rubber tyres | T, G, S | 454 | 463 | 501 | 437 |
| a jackhammer | S | 87.6 | 90.8 | 105 | 83.8 |
| an industrial robot arm | G | 398 | 402 | 723 | 393 |
| an adjustable wrench | T, S | 76.9 | 44.9 | 55.2 | 76.4 |
| a claw hammer |  | 113 | 119 | 144 | 111 |
| a dental crown |  | 1480 | 1470 | 9040 | 1470 |
| a knee implant | G | 1310 | 1280 | 4950 | 1300 |
| a walking cane with a rubber tip | T, L, S | 30.6 | 29.2 | 18.2 | 30.2 |
| a human femur |  | 153 | 154 | 214 | 151 |
| a lumbar vertebra |  | 418 | 424 | 1130 | 415 |
| a skyscraper | L | 218 | 207 | 620 | 216 |
| a thatched stone cottage | L | 897 | 903 | 5710 | 894 |
| a lighthouse |  | 437 | 434 | 1480 | 443 |
| an igloo |  | 1070 | 1080 | 2470 | 1070 |
| a log cabin | L | 1130 | 1140 | 6420 | 1130 |
| the Leaning Tower of Pisa | T, G, S | 422 | 432 | 709 | 341 |
| the Pantheon | L | 935 | 967 | 2190 | 965 |
| Himeji Castle | G | 1420 | — | — | — |
| a natural stone arch | G | 825 | 835 | 2790 | 822 |
| the Taj Mahal |  | 880 | 862 | 3320 | 902 |
| *Median (all objects)* |  | 420 | 424 | 904 | 408 |
| *n* |  | 50 | 47 | 47 | 47 |
| *Median (unflagged)* |  | 441 | 440 | 1510 | 443 |
| *n* |  | 18 | 18 | 18 | 18 |

### Discrepancy at octree depth 8

LaTeX label `tab:si-bf-accuracy-d8`.

*Caption.* Discrepancy of diffused Nitsche from each body-fitted P1 solution at octree depth 8. η_rig and η_rig^H¹: relative L² and H¹ norms of the displacement difference after removing its best-fit rigid motion (in %); ℓ_N/ℓ_P1: compliance ratio (below 1: Nitsche stiffer); s₉₅, s₉₉: Nitsche-to-P1 ratios of the 95th and 99th percentiles of the von Mises stress. Flags, at the session's h_min: T, wall thinner than 4h_min; G, gaps narrower than h_min on over 1% of the surface; L, a load within 3h_min of a support; S, a support piece below 50h_min² or a partial clamp on a section thinner than 4h_min; blank, unflagged. Rows in bold (gray in the PDF and xlsx): η_rig above 10% against at least one mesh. —, no body-fitted mesh (the input surface self-intersects). <sup>†</sup> Nitsche solve converged only to 10⁻²; excluded from the medians. Medians over all objects and over the unflagged ones; n, number of values. Details in the SI section “Error comparison with body-fitted FEM”.

|  |  | Matched DOFs |  |  |  |  | Matched surface |  |  |  |  | Graded |  |  |  |  |
|:---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Object** | **Flags** | **η_rig (%)** | **η_rig^H¹ (%)** | **ℓ_N/ℓ_P1** | **s₉₅** | **s₉₉** | **η_rig (%)** | **η_rig^H¹ (%)** | **ℓ_N/ℓ_P1** | **s₉₅** | **s₉₉** | **η_rig (%)** | **η_rig^H¹ (%)** | **ℓ_N/ℓ_P1** | **s₉₅** | **s₉₉** |
| a TV remote control |  | 2.6 | 5.1 | 0.929 | 0.948 | 0.940 | 2.8 | 5.3 | 0.925 | 0.942 | 0.933 | 2.4 | 4.8 | 0.934 | 0.950 | 0.949 |
| a USB stick |  | 0.43 | 2.0 | 0.938 | 0.965 | 0.924 | 0.49 | 2.1 | 0.934 | 0.963 | 0.915 | 0.32 | 1.9 | 0.949 | 0.972 | 0.931 |
| an electric toothbrush |  | 4.6 | 7.6 | 1.068 | 0.944 | 1.005 | 5.2 | 8.5 | 1.077 | 0.943 | 1.025 | 3.2 | 5.4 | 1.047 | 0.943 | 0.977 |
| a coffee mug | T | 1.8 | 4.3 | 0.943 | 0.954 | 0.936 | 2.0 | 4.7 | 0.938 | 0.951 | 0.933 | 1.8 | 4.3 | 0.944 | 0.953 | 0.938 |
| a computer mouse |  | 3.4 | 16 | 0.975 | 0.996 | 0.970 | 3.1 | 14 | 0.976 | 0.999 | 0.957 | 2.8 | 15 | 0.980 | 1.004 | 0.960 |
| a school chair with a steel frame and a plastic seat | T, S | 4.2 | 5.7 | 0.933 | 0.934 | 0.917 | 5.5 | 7.5 | 0.908 | 0.917 | 0.902 | 4.2 | 5.7 | 0.927 | 0.929 | 0.911 |
| **a glass-top dining table** | T, S | 6.2 | 11 | 0.951 | 0.975 | 0.930 | 5.1 | 9.1 | 0.960 | 0.981 | 0.932 | 10 | 18 | 0.922 | 0.963 | 0.917 |
| a park bench | T, S | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| a bar stool | S | 5.2 | 10 | 0.949 | 0.953 | 0.933 | 5.2 | 10 | 0.949 | 0.954 | 0.931 | 5.6 | 11 | 0.945 | 0.952 | 0.925 |
| a sofa | S | 0.59 | 5.3 | 0.998 | 0.973 | 0.969 | 0.70 | 5.3 | 0.991 | 0.966 | 0.960 | 0.49 | 5.3 | 0.998 | 0.981 | 0.962 |
| a teddy bear |  | 0.56 | 1.8 | 0.929 | 0.939 | 0.958 | 0.60 | 1.8 | 0.929 | 0.985 | 0.951 | 0.53 | 1.7 | 0.937 | 0.990 | 0.951 |
| a wooden rocking horse | T | 2.7 | 5.3 | 0.959 | 0.966 | 0.968 | 2.9 | 5.6 | 0.956 | 0.965 | 0.967 | 2.7 | 5.4 | 0.959 | 0.964 | 0.970 |
| **a pogo stick** | S | 16 | 46 | 0.957 | 0.877 | 1.042 | 16 | 46 | 0.965 | 0.886 | 1.047 | 16 | 46 | 0.957 | 0.881 | 1.042 |
| **a wooden toy train engine** | G, L, S | 10 | 40 | 0.901 | 0.971 | 0.872 | 10 | 41 | 0.905 | 0.975 | 0.869 | 9.7 | 40 | 0.911 | 0.977 | 0.876 |
| **a yo-yo** | G | 16 | 48 | 0.607 | 0.762 | 0.674 | 16 | 48 | 0.596 | 0.751 | 0.663 | 16 | 48 | 0.600 | 0.754 | 0.668 |
| a jelly dessert |  | 1.8 | 18 | 0.976 | 0.971 | 0.972 | 2.2 | 17 | 0.974 | 0.960 | 0.955 | 1.6 | 18 | 0.982 | 0.976 | 0.973 |
| a loaf of bread<sup>†</sup> |  | 2.0 | 16 | 0.971 | 0.998 | 0.966 | 2.7 | 16 | 0.935 | 0.956 | 0.927 | 2.3 | 17 | 0.943 | 0.967 | 0.933 |
| a hamburger | G | 5.3 | 19 | 0.939 | 0.963 | 0.917 | 5.6 | 19 | 0.933 | 0.954 | 0.905 | 3.9 | 19 | 0.954 | 0.970 | 0.935 |
| a layered birthday cake |  | 1.4 | 13 | 0.990 | 0.981 | 0.994 | 1.6 | 14 | 0.991 | 0.974 | 0.987 | 1.3 | 15 | 0.992 | 0.977 | 0.986 |
| a slice of watermelon |  | 2.7 | 15 | 0.947 | 0.968 | 0.935 | 1.9 | 14 | 0.960 | 0.971 | 0.933 | 1.6 | 15 | 0.966 | 0.982 | 0.938 |
| a giraffe | S | 0.84 | 3.0 | 1.048 | 0.988 | 1.034 | 0.89 | 3.1 | 1.051 | 0.988 | 1.032 | 0.87 | 2.9 | 1.032 | 0.984 | 1.029 |
| an elephant | S | 0.42 | 2.5 | 0.993 | 0.998 | 1.003 | 0.49 | 2.6 | 0.994 | 0.997 | 1.002 | 0.45 | 2.7 | 0.995 | 0.998 | 1.002 |
| a rhinoceros | S | 0.69 | 4.8 | 0.991 | 0.985 | 1.005 | 0.75 | 4.7 | 0.992 | 0.997 | 1.003 | 0.69 | 4.8 | 0.993 | 0.993 | 1.005 |
| **a horse** | S | 25 | 53 | 0.967 | 0.965 | 0.980 | 26 | 54 | 0.949 | 0.966 | 0.969 | 26 | 54 | 0.951 | 0.968 | 0.972 |
| a crocodile | S | 1.9 | 5.6 | 0.905 | 0.901 | 0.912 | 2.3 | 5.9 | 0.891 | 0.894 | 0.898 | 2.2 | 5.9 | 0.891 | 0.901 | 0.891 |
| a car suspension control arm with rubber bushings |  | 4.2 | 11 | 0.968 | 0.974 | 0.979 | 4.1 | 11 | 0.964 | 0.972 | 0.975 | 4.2 | 11 | 0.969 | 0.975 | 0.980 |
| **a truck leaf spring** |  | 14 | 24 | 0.831 | 0.856 | 0.727 | 14 | 24 | 0.833 | 0.857 | 0.729 | 15 | 25 | 0.824 | 0.859 | 0.718 |
| a car wheel with its rubber tyre | G | 2.8 | 7.5 | 0.924 | 0.950 | 0.926 | 3.1 | 8.1 | 0.918 | 0.946 | 0.917 | 2.9 | 7.9 | 0.926 | 0.951 | 0.922 |
| a car brake disc | S | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| a crankshaft | G | 5.4 | 14 | 0.769 | 0.797 | 0.753 | 4.7 | 12 | 0.802 | 0.820 | 0.783 | 4.6 | 12 | 0.806 | 0.824 | 0.785 |
| **a road roller with a steel drum and rubber tyres** | T, G, S | 37 | 42 | 0.492 | 0.655 | 0.593 | 37 | 42 | 0.491 | 0.655 | 0.592 | 37 | 42 | 0.489 | 0.653 | 0.590 |
| **a jackhammer** | S | 10 | 16 | 0.842 | 0.983 | 0.836 | 11 | 16 | 0.834 | 0.984 | 0.829 | 11 | 17 | 0.832 | 0.983 | 0.821 |
| **an industrial robot arm** | G | 20 | 46 | 0.556 | 0.737 | 0.607 | 20 | 47 | 0.549 | 0.733 | 0.600 | 20 | 47 | 0.551 | 0.735 | 0.602 |
| an adjustable wrench | T, S | 0.27 | 2.2 | 1.007 | 1.008 | 1.002 | 0.27 | 2.2 | 1.007 | 1.006 | 1.004 | 0.31 | 2.3 | 1.005 | 1.004 | 1.001 |
| a claw hammer |  | 0.42 | 1.8 | 0.951 | 0.955 | 0.968 | 0.45 | 1.9 | 0.949 | 0.953 | 0.962 | 0.39 | 1.7 | 0.953 | 0.955 | 0.971 |
| a dental crown |  | 4.6 | 16 | 0.967 | 0.921 | 0.886 | 4.6 | 16 | 0.967 | 0.917 | 0.885 | 4.5 | 16 | 0.969 | 0.920 | 0.884 |
| **a knee implant** | G | 65 | 80 | 0.456 | 0.487 | 0.428 | 65 | 81 | 0.451 | 0.480 | 0.422 | 65 | 80 | 0.458 | 0.486 | 0.427 |
| a walking cane with a rubber tip | T, L, S | 7.6 | 13 | 0.958 | 0.899 | 0.836 | 6.4 | 11 | 0.967 | 0.913 | 0.869 | 9.0 | 15 | 0.937 | 0.889 | 0.830 |
| a human femur |  | 0.20 | 0.96 | 0.992 | 0.988 | 0.984 | 0.26 | 1.0 | 0.990 | 0.985 | 0.979 | 0.14 | 0.93 | 0.994 | 0.992 | 0.983 |
| a lumbar vertebra |  | 4.1 | 16 | 0.961 | 0.941 | 0.934 | 3.9 | 16 | 0.965 | 0.939 | 0.933 | 3.8 | 16 | 0.966 | 0.941 | 0.934 |
| a skyscraper | L | 0.13 | 0.16 | 0.994 | 0.994 | 0.992 | 0.10 | 0.14 | 1.003 | 0.993 | 0.990 | 0.081 | 0.13 | 1.003 | 0.992 | 0.994 |
| a thatched stone cottage | L | 0.70 | 4.1 | 0.985 | 0.985 | 0.982 | 0.53 | 4.3 | 0.998 | 0.986 | 0.975 | 0.48 | 4.4 | 0.997 | 0.987 | 0.977 |
| a lighthouse |  | 0.90 | 1.4 | 0.994 | 0.997 | 0.991 | 1.6 | 2.2 | 0.996 | 0.991 | 0.992 | 1.3 | 1.9 | 0.996 | 0.992 | 0.992 |
| an igloo |  | 2.5 | 7.9 | 0.971 | 0.965 | 0.952 | 1.6 | 6.4 | 0.991 | 0.981 | 0.977 | 1.5 | 6.8 | 0.988 | 0.981 | 0.977 |
| a log cabin | L | 1.5 | 8.6 | 0.945 | 0.955 | 0.966 | 2.0 | 11 | 0.933 | 0.954 | 0.936 | 1.8 | 11 | 0.939 | 0.961 | 0.935 |
| the Leaning Tower of Pisa | T, G, S | 3.7 | 4.2 | 0.965 | 0.961 | 0.957 | 3.7 | 4.2 | 0.965 | 0.958 | 0.956 | 4.6 | 5.4 | 0.969 | 0.965 | 0.966 |
| the Pantheon | L | 0.94 | 1.1 | 0.992 | 0.984 | 0.972 | 1.2 | 1.3 | 1.005 | 0.991 | 0.981 | 0.96 | 1.1 | 1.003 | 0.989 | 0.985 |
| Himeji Castle | G | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| a natural stone arch | G | 6.6 | 8.3 | 0.776 | 0.867 | 0.797 | 6.7 | 8.4 | 0.773 | 0.864 | 0.792 | 6.7 | 8.3 | 0.776 | 0.865 | 0.796 |
| the Taj Mahal |  | 1.2 | 1.4 | 0.980 | 0.987 | 0.989 | 0.95 | 1.3 | 1.013 | 0.992 | 0.989 | 0.77 | 1.2 | 1.003 | 0.996 | 0.990 |
| *Median (all objects)* |  | 2.7 | 8.1 | 0.958 | 0.964 | 0.954 | 3.0 | 8.5 | 0.960 | 0.961 | 0.943 | 2.8 | 8.1 | 0.956 | 0.966 | 0.950 |
| *n* |  | 46 | 46 | 46 | 46 | 46 | 46 | 46 | 46 | 46 | 46 | 46 | 46 | 46 | 46 | 46 |
| *Median (unflagged)* |  | 2.5 | 7.9 | 0.968 | 0.965 | 0.968 | 1.9 | 8.5 | 0.967 | 0.971 | 0.957 | 1.6 | 6.8 | 0.969 | 0.976 | 0.971 |
| *n* |  | 17 | 17 | 17 | 17 | 17 | 17 | 17 | 17 | 17 | 17 | 17 | 17 | 17 | 17 | 17 |

### Computational cost at octree depth 8

LaTeX label `tab:si-bf-cost-d8`.

*Caption.* Computational cost at octree depth 8: retries and wall-clock times in seconds (GPU, after a warm-up) of the successful attempt; in parentheses, the total over all attempts where failed attempts add more than 0.5%. Solver retries: attempts after the first; mesh retries: failed TetGen calls plus rejected remeshes of the surface the kept mesh was built from (rejections inside unkept size-search trials not counted). Prep.: preparation (Nitsche: boundary conditions, SDF, octree, trimming, solver setup; P1: surface resizing, TetGen, boundary mapping, solver setup). Solve: Newton iteration to relative residual 10⁻⁶; to 10⁻²: the same solve until it first reaches 10⁻². Superscripts: <sup>C</sup>, CPU solve; <sup>R</sup>, reduced GPU solver; both not comparable with GPU times; <sup>†</sup>, converged only to 10⁻², excluded from the median. Flags, at the session's h_min: T, wall thinner than 4h_min; G, gaps narrower than h_min on over 1% of the surface; L, a load within 3h_min of a support; S, a support piece below 50h_min² or a partial clamp on a section thinner than 4h_min; blank, unflagged. —, no body-fitted mesh (the input surface self-intersects). Medians over all objects and over the unflagged ones; n, number of values. Time medians are of successful attempts. Details in the SI section “Error comparison with body-fitted FEM”.

|  |  | Diffused Nitsche |  |  |  | Matched DOFs |  |  |  |  | Matched surface |  |  |  |  | Graded |  |  |  |  |
|:---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Object** | **Flags** | **Solver retries** | **Prep. (s)** | **Solve (s)** | **To 10⁻² (s)** | **Mesh retries** | **Solver retries** | **Prep. (s)** | **Solve (s)** | **To 10⁻² (s)** | **Mesh retries** | **Solver retries** | **Prep. (s)** | **Solve (s)** | **To 10⁻² (s)** | **Mesh retries** | **Solver retries** | **Prep. (s)** | **Solve (s)** | **To 10⁻² (s)** |
| a TV remote control |  | 0 | 0.331 | 0.265 | 0.265 | 0 | 0 | 8.58 | 1.30 | 1.30 | 0 | 0 | 17.2 | 2.65 | 2.65 | 0 | 0 | 9.75 | 1.30 | 1.30 |
| a USB stick |  | 0 | 0.345 | 0.491 | 0.322 | 0 | 0 | 8.08 | 1.79 | 1.30 | 0 | 0 | 15.0 | 3.66 | 2.61 | 0 | 0 | 9.11 | 1.79 | 1.30 |
| an electric toothbrush |  | 0 | 0.256 | 5.87 | 5.47 | 0 | 0 | 4.21 | 2.49 | 2.15 | 0 | 0 | 4.35 | 2.66 | 2.30 | 0 | 0 | 4.58 | 2.42 | 2.09 |
| a coffee mug | T | 0 | 0.973 | 2.89 | 2.10 | 0 | 0 | 47.5 | 13.4 | 7.23 | 0 | 0 | 77.1 | 27.0 | 14.2 | 0 | 0 | 77.8 | 12.7 | 6.94 |
| a computer mouse |  | 0 | 0.738 | 0.429 | 0.307 | 0 | 0 | 18.6 | 1.33 | 0.984 | 0 | 0 | 71.8 | 6.22 | 4.33 | 0 | 0 | 21.5 | 1.31 | 0.968 |
| a school chair with a steel frame and a plastic seat | T, S | 0 | 0.453 | 1.93 | 0.991 | 0 | 1 | 10.6 | 7.69 (10.4) | 3.88 | 0 | 1 | 14.2 | 14.1 (17.6) | 7.20 | 1 | 1 | 38.6 (54.3) | 7.62 (10.3) | 3.82 |
| a glass-top dining table | T, S | 0 | 0.328 | 0.886 | 0.635 | 0 | 1 | 7.72 | 2.15 (4.11) | 2.15 | 0 | 1 | 6.66 | 1.89 (3.75) | 1.89 | 0 | 1 | 33.0 | 3.07 (5.48) | 3.07 |
| a park bench | T, S | 0 | 0.461 | 2.30 | 1.58 | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| a bar stool | S | 0 | 0.436 | 1.71 | 1.18 | 0 | 1 | 14.5 | 6.36 (9.35) | 4.25 | 0 | 1 | 14.1 | 6.22 (9.13) | 4.16 | 0 | 1 | 24.7 | 6.27 (9.82) | 4.18 |
| a sofa | S | 0 | 0.473 | 0.974 | 0.620 | 0 | 0 | 20.4 | 4.44 | 2.84 | 0 | 0 | 56.9 | 14.2 | 8.89 | 0 | 0 | 29.9 | 4.50 | 2.83 |
| a teddy bear |  | 0 | 0.719 | 1.19 | 0.937 | 0 | 0 | 19.1 | 7.48 | 6.06 | 0 | 0 | 59.8 | 33.8 | 27.3 | 0 | 0 | 28.2 | 6.99 | 6.99 |
| a wooden rocking horse | T | 0 | 0.496 | 0.666 | 0.666 | 0 | 1 | 17.0 | 5.16 (8.71) | 5.16 | 0 | 1 | 18.9 | 6.05 (10.0) | 6.05 | 0 | 1 | 27.1 | 4.89 (8.28) | 4.89 |
| a pogo stick | S | 0 | 0.223 | 0.211 | 0.126 | 0 | 1 | 3.72 | 1.31 (2.41) | 0.770 | 0 | 0 | 3.41 | 1.06 | 0.609 | 0 | 1 | 4.30 | 1.33 (2.43) | 0.788 |
| a wooden toy train engine | G, L, S | 0 | 0.498 | 0.574 | 0.385 | 0 | 0 | 16.8 | 2.36 | 1.59 | 0 | 0 | 60.2 | 10.4 | 6.79 | 0 | 0 | 19.4 | 2.31 | 1.61 |
| a yo-yo | G | 0 | 1.26 | 2.06 | 1.28 | 0 | 0 | 75.9 | 11.2 | 6.80 | 0 | 0 | 182 | 49.4 | 29.1 | 0 | 0 | 71.4 | 11.3 | 7.01 |
| a jelly dessert |  | 0 | 1.29 | 1.17 | 0.901 | 0 | 0 | 65.7 | 7.70 | 6.60 | 0 | 1 | 431 | 72.1<sup>R</sup> (1036) | 50.3<sup>R</sup> | 0 | 0 | 97.4 | 11.1 | 8.95 |
| a loaf of bread |  | 7 | 1.49 (9.45) | 1800<sup>C</sup><sup>†</sup> (5754) | 165<sup>C</sup> | 0 | 0 | 40.2 | 23.1 | 3.16 | 0 | 1 | 280 | 368<sup>R</sup> (2717) | 40.8<sup>R</sup> | 0 | 0 | 54.6 | 25.5 | 3.07 |
| a hamburger | G | 0 | 1.31 | 5.25 | 0.408 | 0 | 0 | 40.8 | 25.1 | 3.11 | 0 | 1 | 277 | 338<sup>R</sup> (1115) | 38.5<sup>R</sup> | 0 | 0 | 50.1 | 25.2 | 3.16 |
| a layered birthday cake |  | 0 | 0.731 | 1.21 | 0.748 | 0 | 0 | 79.7 | 9.31 | 7.73 | 0 | 0 | 382 | 53.0 | 36.9 | 0 | 0 | 92.0 | 8.46 | 6.94 |
| a slice of watermelon |  | 0 | 0.888 | 0.489 | 0.489 | 0 | 0 | 19.4 | 2.22 | 1.25 | 2 | 1 | 106 (314) | 285 (304) | 56.8 | 0 | 0 | 23.6 | 2.10 | 2.10 |
| a giraffe | S | 0 | 0.422 | 0.654 | 0.461 | 0 | 1 | 6.85 | 1.99 (3.76) | 1.99 | 0 | 1 | 8.02 | 2.35 (4.33) | 2.35 | 0 | 1 | 10.3 | 1.88 (3.57) | 1.88 |
| an elephant | S | 0 | 0.520 | 0.834 | 0.503 | 0 | 0 | 15.5 | 3.86 | 2.16 | 0 | 0 | 38.7 | 10.9 | 6.09 | 0 | 0 | 22.4 | 3.81 | 2.06 |
| a rhinoceros | S | 0 | 0.509 | 0.560 | 0.357 | 0 | 0 | 13.4 | 2.73 | 1.68 | 0 | 0 | 34.5 | 7.79 | 7.79 | 0 | 0 | 16.9 | 2.58 | 1.59 |
| a horse | S | 0 | 0.557 | 2.28 | 1.22 | 0 | 1 | 13.7 | 6.44 (9.45) | 4.31 | 0 | 1 | 29.2 | 22.7 (28.7) | 9.09 | 0 | 1 | 22.1 | 6.28 (9.21) | 4.21 |
| a crocodile | S | 0 | 0.760 | 1.17 | 0.944 | 0 | 1 | 7.77 | 4.53 (7.29) | 3.27 | 0 | 1 | 25.8 | 4.50 (7.39) | 2.98 | 0 | 1 | 11.2 | 3.08 (4.92) | 2.01 |
| a car suspension control arm with rubber bushings |  | 0 | 1.09 | 0.695 | 0.521 | 0 | 0 | 13.9 | 4.86 | 3.48 | 0 | 0 | 23.4 | 8.48 | 6.18 | 0 | 0 | 27.8 | 4.72 | 3.38 |
| a truck leaf spring |  | 0 | 0.235 | 0.224 | 0.191 | 0 | 0 | 3.75 | 1.69 | 1.34 | 0 | 0 | 3.70 | 1.70 | 1.36 | 0 | 0 | 4.14 | 1.75 | 1.38 |
| a car wheel with its rubber tyre | G | 0 | 1.16 | 2.64 | 1.58 | 0 | 0 | 53.2 | 14.3 | 7.91 | 0 | 0 | 135 | 49.3 | 27.1 | 0 | 0 | 62.9 | 12.5 | 6.84 |
| a car brake disc | S | 0 | 0.754 | 1.20 | 0.752 | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| a crankshaft | G | 0 | 0.408 | 0.506 | 0.382 | 0 | 0 | 13.4 | 2.25 | 2.25 | 0 | 0 | 19.7 | 4.23 | 4.23 | 0 | 0 | 12.0 | 2.10 | 2.10 |
| a road roller with a steel drum and rubber tyres | T, G, S | 0 | 0.496 | 1.97 | 0.795 | 0 | 1 | 16.3 | 5.17 (8.80) | 5.17 | 0 | 1 | 17.7 | 5.52 (9.43) | 5.52 | 0 | 1 | 24.0 | 4.79 (8.23) | 4.79 |
| a jackhammer | S | 1 | 0.248 (0.482) | 0.224 (5.37) | 0.224 | 0 | 0 | 4.62 | 2.42 | 1.66 | 0 | 0 | 5.04 | 2.72 | 1.88 | 0 | 1 | 6.32 | 2.40 (3.74) | 1.68 |
| an industrial robot arm | G | 0 | 0.566 | 0.840 | 0.626 | 0 | 0 | 15.1 | 3.86 | 3.86 | 0 | 0 | 28.2 | 7.48 | 7.48 | 0 | 0 | 27.2 | 3.72 | 3.72 |
| an adjustable wrench | T, S | 0 | 0.280 | 0.242 | 0.160 | 0 | 0 | 3.66 | 1.32 | 0.948 | 0 | 0 | 3.94 | 1.48 | 1.06 | 0 | 0 | 5.25 | 1.81 | 1.28 |
| a claw hammer |  | 0 | 0.339 | 0.285 | 0.185 | 0 | 0 | 5.71 | 1.81 | 1.26 | 0 | 0 | 6.87 | 2.07 | 1.44 | 0 | 0 | 7.01 | 1.76 | 1.24 |
| a dental crown |  | 0 | 1.13 | 1.27 | 0.832 | 0 | 0 | 53.8 | 5.00 | 3.37 | 0 | 0 | 393 | 1455<sup>C</sup> | 1040<sup>C</sup> | 0 | 0 | 72.1 | 4.70 | 3.22 |
| a knee implant | G | 0 | 0.776 | 1.64 | 0.986 | 0 | 0 | 47.1 | 10.9 | 6.36 | 0 | 0 | 190 | 726<sup>C</sup> | 507<sup>C</sup> | 0 | 0 | 77.0 | 10.4 | 6.08 |
| a walking cane with a rubber tip | T, L, S | 0 | 0.195 | 0.162 | 0.136 | 0 | 0 | 3.49 | 1.16 | 0.824 | 0 | 0 | 3.29 | 0.941 | 0.675 | 0 | 0 | 3.67 | 1.14 | 0.804 |
| a human femur |  | 0 | 0.322 | 0.392 | 0.249 | 0 | 0 | 6.79 | 2.52 | 1.51 | 0 | 0 | 9.00 | 3.40 | 1.98 | 0 | 0 | 9.18 | 2.41 | 1.46 |
| a lumbar vertebra |  | 0 | 0.671 | 0.533 | 0.351 | 0 | 0 | 16.3 | 3.33 | 2.49 | 0 | 0 | 43.8 | 9.51 | 4.33 | 0 | 0 | 31.8 | 3.40 | 1.56 |
| a skyscraper | L | 0 | 0.342 | 0.284 | 0.204 | 0 | 0 | 10.0 | 1.14 | 0.753 | 0 | 0 | 23.7 | 3.40 | 2.18 | 0 | 0 | 10.4 | 1.15 | 0.763 |
| a thatched stone cottage | L | 0 | 0.797 | 0.726 | 0.507 | 0 | 0 | 37.6 | 3.98 | 2.22 | 0 | 0 | 233 | 2732<sup>C</sup> | 2012<sup>C</sup> | 0 | 0 | 99.7 | 2.28 | 2.28 |
| a lighthouse |  | 0 | 0.516 | 0.837 | 0.508 | 0 | 0 | 18.5 | 2.77 | 1.78 | 0 | 0 | 50.3 | 12.5 | 7.90 | 0 | 0 | 19.1 | 3.77 | 2.36 |
| an igloo |  | 0 | 1.34 | 0.958 | 0.641 | 0 | 0 | 39.7 | 4.00 | 2.75 | 0 | 0 | 90.2 | 11.6 | 7.49 | 0 | 0 | 60.9 | 3.70 | 2.55 |
| a log cabin | L | 0 | 0.884 | 1.12 | 0.733 | 0 | 0 | 46.9 | 4.99 | 3.38 | 0 | 0 | 269 | 2165<sup>C</sup> | 1032<sup>C</sup> | 0 | 0 | 56.2 | 6.13 | 4.38 |
| the Leaning Tower of Pisa | T, G, S | 0 | 0.470 | 0.805 | 0.499 | 0 | 1 | 15.2 | 7.09 (10.5) | 2.54 | 0 | 1 | 26.4 | 12.0 (17.5) | 4.05 | 9 | 1 | 12.9 (92.7) | 5.61 (8.25) | 3.70 |
| the Pantheon | L | 0 | 0.954 | 1.19 | 0.737 | 0 | 0 | 32.9 | 4.93 | 3.27 | 0 | 0 | 76.4 | 11.6 | 7.71 | 0 | 0 | 45.0 | 5.04 | 3.35 |
| Himeji Castle | G | 0 | 0.971 | 1.88 | 1.14 | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — |
| a natural stone arch | G | 0 | 1.19 | 1.09 | 0.752 | 1 | 0 | 80.9 | 7.73 | 5.62 | 0 | 0 | 229 | 30.0 | 30.0 | 0 | 0 | 108 | 7.03 | 5.03 |
| the Taj Mahal |  | 0 | 0.941 | 1.27 | 0.822 | 0 | 0 | 76.3 | 5.21 | 2.90 | 0 | 0 | 267 | 33.4 | 20.9 | 0 | 0 | 150 | 6.11 | 3.47 |
| *Median (all objects)* |  | 0 | 0.539 | 0.886 | 0.631 | 0 | 0 | 16.3 | 4.00 | 2.75 | 0 | 0 | 34.5 | 10.4 | 6.79 | 0 | 0 | 24.7 | 3.77 | 2.83 |
| *n* |  | 50 | 50 | 49 | 50 | 47 | 47 | 47 | 47 | 47 | 47 | 47 | 47 | 47 | 47 | 47 | 47 | 47 | 47 | 47 |
| *Median (unflagged)* |  | 0 | 0.725 | 0.695 | 0.514 | 0 | 0 | 18.5 | 3.05 | 2.32 | 0 | 0 | 55.0 | 10.5 | 6.83 | 0 | 0 | 25.7 | 3.55 | 2.23 |
| *n* |  | 18 | 18 | 17 | 18 | 18 | 18 | 18 | 18 | 18 | 18 | 18 | 18 | 18 | 18 | 18 | 18 | 18 | 18 | 18 |


## Definitions and provenance

The tables carry no notes; these definitions complement the captions, and symbols follow the SI text ("Error comparison with body-fitted FEM").

**Degrees of freedom.** Diffused Nitsche: 3 × the free (inner) nodes of the trimmed octree at the depth compared.
Body-fitted P1: 3 × the tetrahedral mesh's vertices. Matched DOFs: vertex count targeted at the Nitsche node
count (secant search of up to six trials over the edge length s*, the closest trial kept). Matched surface: surface triangles of edge
length h_min. Graded: h_min at the surface, interior sized by c × the local octree leaf size (TetGen -m), vertex
count targeted as for matched DOFs. Eleven entries (9 matched-DOF, 2 graded) end outside 5 % of the target vertex count.

**Discrepancy measures** (against that P1 solution, on the P1 mesh's second-order quadrature over the body Ω;
e = u_N − u_P1). r* is the best-fit infinitesimal rigid motion of e (six modes, weighted least squares at the
quadrature points).
- η_rig = ‖e − r*‖_L² / ‖u_P1‖_L², the rigid-removed relative L² discrepancy (the headline measure).
- η_rig^H¹ = ‖e − r*‖_H¹ / ‖u_P1‖_H¹, with ‖v‖²_H¹ = ∫|v|² + ∫|∇v|²_F, the same r* (fitted in L², not refitted),
  the same quadrature points and each method's own displacement gradient (P1: constant per tetrahedron; diffused
  Nitsche: the trilinear gradient of its octree cell), the arrays the stress measures use. An infinitesimal
  rotation has a constant skew gradient, so removing r* also changes the gradient part. The norm mixes units
  (lengths in metres): for parts much smaller than 1 m the gradient term dominates. The gradient-only ratio and
  the discrepancy without rigid removal (η) are in the xlsx.
- ℓ_N/ℓ_P1 = ℓ(u_N)/ℓ(u_P1), the compliance ratio, ℓ the work of the P1 nodal loads; below 1 means diffused
  Nitsche is stiffer.
- s₉₅, s₉₉: Nitsche-to-P1 ratios of the volume-weighted 95th and 99th percentiles of the von Mises stress (Cauchy
  stress from each method's own gradient, the same neo-Hookean material).

**Cost** (wall-clock seconds, GPU-synchronized, after an untimed warm-up in the same process). A value is that of
the successful attempt (for P1, on the kept mesh); a value in parentheses is the total over all attempts, shown
where failed attempts add more than 0.5 %. Successful size-search trials that were not kept are in neither.
- Diffused Nitsche solver retries: fallback paths run after the first, GPU geometric multigrid on the octree
  (which hands a linear solve it cannot do to algebraic multigrid itself): the same with the tangent assembled in
  float64 (only when the multigrid reports the float32 tangent indefinite), algebraic multigrid (unless it already
  failed inside the first path), more Krylov iterations (only after an iteration-limit failure), a second
  algebraic multigrid implementation, the same with a 500E penalty cap (uniform materials only), diagonal
  scaling, direct linear solves on the CPU, the same with 10 load steps and line search, the same at the session
  tolerance; skipped paths not counted. Every path is a full rerun, so a Nitsche retry repeats preparation and solve. Preparation: surface
  load, case parse, boundary-condition resolution, SDF and octree, solver build and trimming, case build; over
  all attempts, the sum over the paths run with the case build counted once (it is measured once and added into
  every path's preparation).
- P1 mesh retries: failed TetGen calls (crash, error or 30-min time-out, followed by the next switch variant on
  the matched-surface mesh — surface preservation toggled, then a looser quality bound —, by a 15 % larger size
  in a size-search trial, or by the graded search repeated without surface preservation), plus remeshes redone
  with a tighter distance bound and fallbacks to the source surface, in the kept mesh's build or a failed one. A
  rejected remesh counts as one retry. Failed size-search trials (30-min TetGen time-outs included) are retries;
  successful trials that were not kept are not, and nothing in them is counted. Meshing is the only part of P1
  preparation that is retried.
- P1 solver retries: failed GPU solver paths (algebraic multigrid, more Krylov iterations, a second algebraic
  multigrid implementation, diagonal scaling; each its own record) plus failed CPU-solver runs (before the
  reduced GPU solver). Meshes of 1.6 million vertices or more go straight to the CPU solver, which is not a
  retry.
- P1 preparation: surface resizing (with its self-intersection checks and any remesh redo), sizing field,
  TetGen, boundary mapping, boundary-condition transfer and solver setup of the kept mesh; over all attempts,
  plus the recorded time of every failed TetGen call. (The stored `prep_seconds_incl_failed_tetgen` also adds
  failed self-intersection checks, which are either inside the kept build's resizing time already or belong to
  unused trials; it is in the xlsx as "preparation, all attempts, stored".)
- Solve: Newton iteration to the common relative tolerance 10⁻⁶; over all attempts, plus every failed attempt's
  recorded time (diffused Nitsche: its solve phases; P1: solver setup and solve until it failed, without the
  boundary mapping and transfer the attempt repeated) plus the wall time of every failed CPU-solver run (GNU time;
  includes its assembly and factorization). To 10⁻²: the same successful solve up to its first Newton iterate at
  the session tolerance 10⁻² (from the Newton log).
- CPU solves (P1: direct-factorization Newton solver; diffused Nitsche: direct linear solves) and reduced-GPU
  solves (full Newton, torch tangent and JAX-AMG) are marked in the cost tables; their times are not comparable
  with GPU times.

**Not recorded** (so not in the all-attempts totals): the boundary mapping and transfer a failed P1 solve attempt
redid before its setup; the resizing and setup time of a failed TetGen call's build; the warm-ups (excluded by
design); a session rerun of the batch driver (a job killed as hung or ended without finishing resumes from
the recorded attempts, so the wall time lost to the first job is in no field; this run had none); the CPU solver's in-run
switch from modified to full Newton is inside its one run's time; the time to 10⁻² of a failed attempt.
No repair round ran.

**Medians** as in `summarize.py`: over every object with a value and over the unflagged ones; n per column.
Entries that converged only to a looser tolerance are left out of the metric medians; CPU and reduced-GPU times
are in the time medians. Time and retry medians are of the successful-attempt values. One deviation from summarize.py: the depth-8 Nitsche solve time of a loaf of bread (converged only to 10⁻²) is left out of the Nitsche solve median (n 49 instead of 50; median over all objects 0.886 s instead of 0.922 s, over unflagged 0.695 s instead of 0.766 s).

