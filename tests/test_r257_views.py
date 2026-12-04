"""Spatial augmentation and dense alignment must describe the same pixels."""

import torch

from r257.config import load_recipe
from r257.data.masking import hole_rectangles, paired_local_boxes
from r257.data.render import _fractional_resize_cpu
from r257.data.sampling import primary_parameters
from r257.geometry import orient_pixels, source_centers


def test_dense_cell_centers_follow_the_rendered_d4_view():
    # Encode the original x/y pixel centers in two image channels.
    centers = torch.arange(8, dtype=torch.float32) + 0.5
    y, x = torch.meshgrid(centers, centers, indexing="ij")
    pixels = torch.stack((x, y))[None]
    for flip in (False, True):
        for turns in range(4):
            for vflip in (False, True):
                box = torch.tensor([[13, 21, 8, 8, flip, turns, vflip]], dtype=torch.int32)
                cropped = pixels.flip((-1,)) if flip else pixels
                rendered = orient_pixels(cropped, box)[0]
                source_x, source_y = source_centers(box, 8, 8)
                torch.testing.assert_close(rendered[0] + 21, source_x[0], rtol=0, atol=0)
                torch.testing.assert_close(rendered[1] + 13, source_y[0], rtol=0, atol=0)


def test_paired_holes_share_the_application_draw_and_local_source_edges():
    config = load_recipe()
    config["batch_size"] = 24
    boxes, _ = primary_parameters(config, 7500, "cpu")
    active, rectangles, masks = hole_rectangles(boxes, config, 7500)
    areas = masks.sum((-1, -2))
    assert active.any() and not active.all()
    assert torch.equal(areas > 0, active.expand_as(areas))
    assert ((areas[:, active] == 25) | (areas[:, active] == 30)).all()
    side = config["intervention"]["grid"]
    cropped = paired_local_boxes(boxes, rectangles, active, side)
    torch.testing.assert_close(cropped[~active], boxes[~active].float())
    torch.testing.assert_close(cropped[:, 4:], boxes[:, 4:].float())

    # The bounding box of selected global cell centers, expanded by half a cell,
    # must coincide with the paired local's edges in the unaugmented image.
    xx, yy = source_centers(boxes[:, :2].transpose(0, 1), side, side)
    for view in (0, 1):
        for i in active.nonzero().flatten().tolist():
            top, left, height, width = cropped[i, 2 + view, :4]
            h, w = boxes[i, view, 2:4] / side
            x, y = xx[view, i][masks[view, i]], yy[view, i][masks[view, i]]
            torch.testing.assert_close(
                torch.stack((x.min() - w / 2, y.min() - h / 2, x.max() + w / 2, y.max() + h / 2)),
                torch.stack((left, top, left + width, top + height)),
            )


def test_fractional_render_respects_crop_edges_and_horizontal_flip():
    source = torch.full((1, 3, 96, 96), 200, dtype=torch.uint8)
    source[:, :, 15:30, 10:40] = torch.arange(30, dtype=torch.uint8)
    boxes = torch.tensor([[15.1, 10.1, 14.5, 29.5, 0, 0, 0], [15.1, 10.1, 14.5, 29.5, 1, 0, 0]])
    crops = _fractional_resize_cpu(source, torch.zeros(2, dtype=torch.long), boxes, 48)
    assert crops.max() <= 30
    assert torch.equal(crops[0].flip((-1,)), crops[1])
