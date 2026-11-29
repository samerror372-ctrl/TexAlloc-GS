# Data contract

```text
scene/
  images/                 RGB images at the intended comparison resolution
  sparse/0/
    cameras.bin           or COLMAP text equivalents
    images.bin
    points3D.bin
    points3D.ply           generated from COLMAP points when absent
```

The retained reader sorts cameras by image name and applies the original every-eighth-view held-out split with evaluation enabled. Training and scoring use training cameras only. All original SfM points are retained. A deterministic16×16 grid on each of six bounding-box faces adds1,536 points with opacity0.05; SfM points use opacity0.1.

Use `--images images_4` or `--images images_2` when those are the intended prepared dataset images. `--resolution 1` keeps their size. The default `--resolution -1` retains the inherited auto-resize behavior for images wider than1600 pixels. Do not combine a different source resolution with a claim of matching the frozen prepared-data protocol.

The current protocol was checked on prepared Mip-NeRF360, Tanks&Temples and Deep Blending scenes. Raw datasets are not copied into the repository. The scene name selects only a bundled extra-parent quota; it does not silently change learning rates or initialization.

Texture caches are data artifacts. Newly computed caches use raw image hashes and the four-scale RGB descriptor identity. Imported historical caches require matching image names, dimensions and decoded pixel hashes. No test image is used for a training texture cache.
