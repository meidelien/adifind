# Tumor Detection Model

## Optional File

The Docker build downloads this checkpoint automatically. To seed a build with a local copy, place:

- **`adifind_tumor.pth`** - The canonical AdiFind tumor checkpoint

## Notes

- This model is **optional**.
- The file must keep the canonical name `adifind_tumor.pth`.
- Legacy checkpoint filenames are not supported.
- If this file is not bundled, it is downloaded automatically during image build.

## After Adding the Model

Rebuild the image:

```bash
docker compose build adifind-gpu
docker compose build adifind-cpu
```
