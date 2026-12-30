"""Explicitly supplied safe initialization volume, never measured sensor evidence.

A prior is not inferred from silence and does not grow or follow the robot. The
caller must confirm this patch is flat and clear for the current initialization.
Only complete voxel cubes contained in the cylinder are authorized. Coverage
continues to use raw observations, not this navigation-only prior.
"""
import numpy as np


class KnownStartRegion:
    def __init__(self,grid,center,radius,height,ground_z=0.):
        self.center=np.asarray(center[:2],float)
        self.radius=float(radius);self.height=float(height);self.ground_z=float(ground_z)
        if (self.center.shape!=(2,) or not np.isfinite(self.center).all() or not np.isfinite(self.ground_z)
                or not .1<=self.radius<=2. or not .1<=self.height<=2.):
            raise ValueError('Known-start prior must be an explicit finite local patch')
        r=grid.resolution/2
        xy=grid.grid_to_world(np.indices(grid.shape[:2]).transpose(1,2,0))
        # Farthest cube XY corner, not just its centre, must be inside the disk.
        far=np.linalg.norm(abs(xy-self.center)+r,axis=2)
        support=far<=self.radius+1e-9
        zlo=grid.origin[2]+np.arange(grid.shape[2])*grid.resolution
        zz=(zlo>=ground_z-1e-9)&(zlo+grid.resolution<=ground_z+height+1e-9)
        self.free=support[:,:,None]&zz[None,None,:]
        self.support=support

    def report(self):
        return dict(source='explicit_known_safe_start_patch_NOT_observed',center=self.center.tolist(),
                    radius_m=self.radius,height_m=self.height,ground_z=self.ground_z,
                    fixed_in_world=True,counts_as_coverage=False)
