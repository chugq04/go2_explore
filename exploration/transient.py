"""Reconcile a sparse moving-hit layer against real through beams.

All hits are fused and block immediately. Only NEW, short-lived returns in a
measured moving cluster in previously free space can be retracted. Expiry,
ambiguity, stationary returns and loss of a track all leave occupancy intact.
No writes to free, support, raw history, camera targets or votes.
"""
import numpy as np
from scipy.spatial import cKDTree


class TransientLayer:
    def __init__(self):
        self.pending = {}
        self.recent = []
        self.last = -np.inf
        self.registered = 0
        self.onset_registered = 0
        self.cleared = []

    def reconcile(self,m,points,sensor,t,tracks):
        if not m.outlier_cleanup or m.stamp != t or t <= self.last:
            return
        self.last = t
        points = points[np.isfinite(points).all(axis=1)]
        # Retain short lidar gaps for *bracketed* association. Future
        # predictions cannot nominate or free any surface.
        self.recent = [frame for frame in self.recent if t-frame[0] <= .31]
        if tracks:
            # A track needs multiple associated detections before motion can
            # be established. Keep the measured centres from that interval.
            # A prediction without a detection cannot nominate an onset hit.
            tentative = {a.number:(a.detection[1].copy(),a.radius) for a in tracks
                         if not a.moving and a.last == t}
            self.recent.append((t,points,tentative))
        for a in tracks:
            if (not a.moving or a.last != t or np.linalg.norm(a.x[2:]) < .19
                    or t-a.born < .19):
                continue
            for stamp,cloud,tentative in self.recent:
                centre = a.x[:2]
                radius = a.radius
                onset = a.number in tentative
                if onset:
                    # Use each exact detection once, only after confirmation
                    # by the same track. Start counting through beams now.
                    centre,radius = tentative.pop(a.number)
                elif stamp != t:
                    prev = getattr(a,'previous_detection',None)
                    if prev is None or not prev[0]<stamp<t or t-prev[0]>.31:
                        continue
                    centre = prev[1]+(stamp-prev[0])/(t-prev[0])*(a.detection[1]-prev[1])
                use = ((cloud[:,2] > m.floor_tolerance) & (cloud[:,2] < 1.95)
                       & (np.linalg.norm(cloud[:,:2]-centre,axis=1) < min(.4,radius+.055)))
                ids = m.world_to_grid(cloud[use])
                keys = np.unique(np.ravel_multi_index(ids[m._valid(ids)].T,m.shape))
                for k in keys:
                    meta = m._hit_meta.get(k)
                    if (not meta or meta['last_seen'] != stamp or meta['first_seen'] < a.born-.001
                            or stamp-meta['first_seen'] > .4+1.e-9 or meta['prior_free_scans'] < 3
                            or meta['frame_count'] > 5 or meta['cleared']):
                        continue
                    if k not in self.pending:
                        self.registered += 1
                        self.onset_registered += int(onset)
                    self.pending[k] = [stamp,meta['frame_count'],int(m.free_scan_counts.flat[k]),0,a.number]
        if not self.pending:
            return
        candidates = []
        for k,entry in list(self.pending.items()):
            meta = m._hit_meta[k]
            # A later hit outside the associated segment permanently protects
            # the evidence. Dropping a candidate never opens a voxel.
            if (meta['last_seen'] != entry[0] or meta['frame_count'] != entry[1]
                    or meta['cleared'] or t-entry[0] > 15.):
                del self.pending[k]
            elif t-entry[0] >= .2:
                candidates.append(k)
        if not candidates or not len(points):
            return
        v = points-sensor
        lengths = np.linalg.norm(v,axis=1)
        valid = lengths > .1
        lengths = lengths[valid]
        if not len(lengths):
            return
        unit = v[valid]/lengths[:,None]
        target = np.array([m._hit_meta[k]['centroid'] for k in candidates])-sensor
        dist = np.linalg.norm(target,axis=1)
        # Nearest angular beam only, checked at the actual hit centroid.
        # Occluders and short rays fail closed even at the same angle.
        _,idx = cKDTree(unit).query(target/np.maximum(dist[:,None],1.e-8))
        along = np.sum(target*unit[idx],axis=1)
        perp = np.linalg.norm(target-along[:,None]*unit[idx],axis=1)
        ok = ((along > .1) & (perp <= .0125) & (lengths[idx] >= along+.1)
              & (m.max_range >= along+.1))
        for j in np.flatnonzero(ok):
            k = candidates[j]
            entry = self.pending[k]
            entry[3] += 1
            cell = np.unravel_index(k,m.shape)
            if (entry[3] < 4 or t-entry[0] < .8 or not m.support_hits[cell[:2]]
                    or not m.free[cell] or int(m.free_scan_counts[cell])-entry[2] < 4
                    or not m.hits[cell]):
                continue
            m.hits[cell] = 0
            m._hit_meta[k]['cleared'] = True
            self.cleared.append(dict(t=t,cell=list(cell),track=entry[4],
                                     last_hit=entry[0],counterframes=entry[3]))
            del self.pending[k]

    def report(self):
        return dict(registered=self.registered,onset_registered=self.onset_registered,pending=len(self.pending),
                    cleared_count=len(self.cleared),proofs=self.cleared)
