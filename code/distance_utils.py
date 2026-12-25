"""Sample coarse distance grids without discarding full-resolution adipocytes."""

import numpy as np
from scipy.ndimage import distance_transform_edt


def tumor_instance_labels(tumor_mask):
    """Use the same instance IDs for distance associations and QuPath export.

    Retain explicit instance labels, including disconnected parts of one tumor.
    Older bool/uint8 binary masks use 8-connected components.
    """
    from scipy.ndimage import label

    labels = np.asarray(tumor_mask)
    positive_labels = np.unique(labels[labels > 0])
    if (labels.dtype in (np.dtype(bool), np.dtype(np.uint8))
            and len(positive_labels) == 1 and positive_labels[0] == 1):
        return label(labels > 0, structure=np.ones((3, 3), dtype=np.uint8))[0]
    return labels


def signed_tumor_edge_distance_map(tumor_labels, spacing, outside_distances):
    """Signed distance to boundary-pixel centers on the tumor analysis grid.

    A boundary pixel has a different label in its 8-neighborhood, including
    background outside the image. Instance interfaces and polygon holes count
    as edges. Exterior distances keep the existing distance-to-mask definition.
    """
    labels = np.asarray(tumor_labels)
    inside = labels > 0
    padded = np.pad(labels, 1, mode='constant')
    boundary = np.zeros(labels.shape, dtype=bool)
    height, width = labels.shape
    for dy in range(3):
        for dx in range(3):
            if dy != 1 or dx != 1:
                boundary |= inside & (labels != padded[dy:dy + height, dx:dx + width])
    signed = distance_transform_edt(~boundary, sampling=spacing)
    signed[inside] *= -1
    signed[~inside] = outside_distances[~inside]
    return signed


def sample_adipocyte_distances(mask_areas, full_mask, distance_map,
                              nearest_tumor_labels=None, properties=None,
                              signed_distance_map=None):
    """Return mask distances, tumor IDs and optional signed edge clearances.

    Project every occupied cell pixel onto the distance grid instead of resizing
    the label mask: small cells and IDs above 65535 must survive this operation.
    Distances retain the spatial precision of the supplied tumor grid.
    Signed distances use the closest point to the boundary on either side of
    it; cells that touch or cross the boundary receive zero. Missing cells
    receive None in the signed measurements, rather than a negative sentinel.
    """
    distances = {aid: -1.0 for aid in mask_areas}
    closest_ids = {}
    signed_distances = {aid: None for aid in mask_areas} if signed_distance_map is not None else {}
    if not distances:
        return distances, closest_ids, signed_distances

    if properties and all(aid in properties and 'bbox' in properties[aid] for aid in mask_areas):
        boxes = ((aid, properties[aid]['bbox']) for aid in mask_areas)
    else:
        from skimage.measure import regionprops
        boxes = ((int(prop.label), prop.bbox) for prop in regionprops(full_mask)
                 if prop.label in distances)

    gh, gw = distance_map.shape
    height, width = full_mask.shape
    for aid, box in boxes:
        y0, x0, y1, x1 = map(int, box)
        yy, xx = np.nonzero(np.asarray(full_mask[y0:y1, x0:x1]) == aid)
        if not len(xx):
            continue
        gy = np.minimum(gh - 1, (yy + y0) * gh // height)
        gx = np.minimum(gw - 1, (xx + x0) * gw // width)
        values = distance_map[gy, gx]
        minimum = int(np.argmin(values))
        distances[aid] = float(values[minimum])
        if signed_distance_map is not None:
            signed_values = signed_distance_map[gy, gx]
            if np.all(signed_values < 0):
                # Use the nearest cell edge, not the deepest interior pixel.
                minimum = int(np.argmax(signed_values))
                signed_distances[aid] = float(signed_values[minimum])
            elif np.all(signed_values > 0):
                minimum = int(np.argmin(signed_values))
                signed_distances[aid] = float(signed_values[minimum])
            else:
                # Touching or straddling a mask boundary has zero separation.
                signed_distances[aid] = 0.0
                interior = np.flatnonzero(signed_values <= 0)
                minimum = int(interior[np.argmax(signed_values[interior])])
        if nearest_tumor_labels is not None:
            closest_id = int(nearest_tumor_labels[gy[minimum], gx[minimum]])
            if closest_id > 0:
                closest_ids[aid] = closest_id
    return distances, closest_ids, signed_distances
