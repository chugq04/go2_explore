import unittest
import numpy as np
from .box_union import contains_box


class BoxUnionTests(unittest.TestCase):
    def test_adjacent_intervals_cover_a_box(self):
        b=np.array([[[0,0,0],[1,.5,1]],[[0,.5,0],[1,1,1]]],float)
        self.assertTrue(contains_box(b,[.1,.1,.1],[.9,.9,.9]))

    def test_corner_tests_cannot_hide_an_internal_hole(self):
        b=np.array([[[0,0,0],[.1,1,1]],[[.9,0,0],[1,1,1]],
                    [[0,0,0],[1,.1,1]],[[0,.9,0],[1,1,1]],
                    [[0,0,0],[1,1,.1]],[[0,0,.9],[1,1,1]]],float)
        self.assertFalse(contains_box(b,[0,0,0],[1,1,1]))
        self.assertTrue(contains_box(b,[0,.2,.2],[.05,.8,.8]))

    def test_zero_thickness_slice_still_requires_coverage(self):
        b=np.array([[[0,0,0],[1,.4,1]]],float)
        self.assertFalse(contains_box(b,[.2,.5,.2],[.8,.5,.8]))
        self.assertTrue(contains_box(b,[.2,.4,.2],[.8,.4,.8]))

    def test_overlapping_partitions_cover(self):
        b=np.array([[[0,0,0],[.6,1,1]],[[.4,0,0],[1,1,1]]],float)
        self.assertTrue(contains_box(b,[0,0,0],[1,1,1]))


if __name__=='__main__':unittest.main()
