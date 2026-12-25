# Adipocyte Detection Model

## Required File

The Docker build downloads this checkpoint automatically. To seed a build with a local copy, place:

- **`adifind_adipocyte.pth`** - The canonical AdiFind adipocyte checkpoint

## Notes

- This model is **required** for actual adipocyte inference.
- The file must keep the canonical name `adifind_adipocyte.pth`.
- Legacy checkpoint filenames are not supported.
- If this file is not bundled, it is downloaded automatically during image build.

## After Adding the Model

Rebuild the image:

```bash
docker compose build adifind-gpu
docker compose build adifind-cpu
```
