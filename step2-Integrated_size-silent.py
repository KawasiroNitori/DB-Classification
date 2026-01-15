#!/usr/bin/env python
# coding: utf-8

 


# functions
import numpy as np
from scipy.spatial import ConvexHull, HalfspaceIntersection, QhullError
from scipy.spatial.distance import pdist
from scipy.optimize import linprog
from tqdm import trange, tqdm
import pickle
from itertools import product
from dataclasses import dataclass


def moving_average_centered(a, n=3):
    a = np.asarray(a, dtype=float)
    kernel = np.ones(n) / n
    return np.convolve(a, kernel, mode='same')


def calc_LCH(traj, tau=3, avg=False, method='ETE'):
    T = len(traj); val = np.zeros(T); 
    print('Calculating '+ method + ' with tau=', tau )
    if method == 'ETE':
        ETE = np.zeros(T); contour = np.zeros(T)
        for i in range(tau, T-tau):
            traj_sub = traj[i-tau: i+tau]; 
            ETE[i] = np.linalg.norm(traj_sub[-1]-traj_sub[0])
            contour[i] = np.sum(np.linalg.norm(np.diff(traj_sub, axis = 0), axis = 1))
        val[tau:T-tau] = ETE[tau:T-tau]/contour[tau:T-tau]
        val[:tau]=val[tau]; val[T-tau:]=val[T-tau]
        
    elif method == 'LCH':
        LCH_r = np.zeros(T); contour = np.zeros(T)
        for i in range(tau, T-tau):
            traj_sub = traj[i-tau: i+tau]; 
            LCH = ConvexHull(traj_sub, qhull_options="QJ")
            LCH_r[i] = np.max(pdist(traj_sub[LCH.vertices]))
            contour[i] = np.sum(np.linalg.norm(np.diff(traj_sub, axis = 0), axis = 1))
        val[tau:T-tau] = LCH_r[tau:T-tau]/contour[tau:T-tau]
        val[:tau]=val[tau]; val[T-tau:]=val[T-tau-1]
    
    if avg:
        return moving_average_centered(val, tau)
    else:
        return val


def label_traj(traj, val, perc=80, wt_label=1): 
    print(f"Labeling traj with perc={perc}, wt_label={wt_label}...")
    label = np.zeros(len(traj))
    val_c = np.percentile(val, perc) # val>val_c: ft
    label[val<val_c] = wt_label
    return label


def label_traj_mod(traj, val, perc=80, wt_label=1, tau_pad=0):

    print(f"Labeling traj with perc={perc}, wt_label={wt_label}, tau_pad={tau_pad}...")

    val = np.asarray(val)
    label = np.zeros(len(val), dtype=np.int8)

    val_c = np.percentile(val, perc)
    wt_mask = (val < val_c)
    label[wt_mask] = wt_label

    if tau_pad and tau_pad > 0:
        nonwt_mask = ~wt_mask  # True where label is non-wt
        # Dilate non-wt by tau_pad on both sides via 1D convolution
        kernel = np.ones(2 * tau_pad + 1, dtype=np.int8)
        nonwt_dilated = np.convolve(nonwt_mask.astype(np.int8), kernel, mode="same") > 0

        # Enforce dilated non-wt: anything in nonwt_dilated cannot be waiting
        label[nonwt_dilated] = 0

    return label

def waiting_idx(traj, label, wt_label=1, min_wt=0): # Exlusive, return: (T_wt, 2)
    T, Tl = traj.shape[0], label.shape[0]
    if T != Tl:
        raise ValueError("Check label or traj length!")
    if wt_label!=1:
        print(f"Indexing wt with label={wt_label}...")
    mask = (label==wt_label) 
    d = np.diff(np.concatenate(([0], mask.astype(int), [0])))
    starts = (np.where(d == 1)[0]).astype(int)
    ends   = (np.where(d == -1)[0]).astype(int)

    # exclude short waiting
    if min_wt!=0:
        print(f"Short wt(<{min_wt}) are excluded...")
    lengths = ends - starts
    keep = lengths > min_wt
    starts = starts[keep]; ends = ends[keep]
    print(f"Indexing done! Total wt # = {len(starts)}")
    return np.column_stack((starts, ends))  


def wt_stat(traj, wt_idx, dt=1.0): # return: N_wt, wt, dx_wt
    N_wt = len(wt_idx)
    wt = (wt_idx[:, 1]-wt_idx[:, 0]) * dt
    dx_wt = np.linalg.norm(traj[wt_idx[:, 1]-1]-traj[wt_idx[:, 0]], axis=1)
    return N_wt, wt, dx_wt


def ft_stat(traj, wt_idx, dt=1.0): # return: N_ft, ft, dx_ft
    ft_st = wt_idx[:-1, 1]; ft_ed = wt_idx[1:, 0]
    N_ft = len(ft_st)
    ft = (ft_ed-ft_st) * dt
    dx_ft = np.linalg.norm(traj[ft_ed-1]-traj[ft_st], axis=1)
    return N_ft, ft, dx_ft




data = np.load('../trajs_dt1_r10_Pe200_geom50_curr_ens.npy')[:-1, :]; print(f'data:../trajs_dt1_r10_Pe200_geom50_curr_ens.npy with', np.shape(data))
print('---------------------------')
T = np.shape(data)[0]; 

######################################################
# 데이터 입력


import argparse

parser = argparse.ArgumentParser(
description = 'This is underdamped Langevin-dynamics simulator.')

parser.add_argument('--N', help='number of ensemble', type=int)
parser.add_argument('--tau', help='tau', type=int)
parser.add_argument('--perc', help='perc', type=int)

parser.add_argument('--alpha', help='diffusion coefficient/m for reg 1', type=float)
parser.add_argument('--beta', help='diffusion coefficient/m for reg 2', type=float)

parser.add_argument('--DIR', help='Set the directory to save a file', default='./result/')

args = parser.parse_args()
DIR = args.DIR
filename = 'LCH'

# default values of the parameters; dt 작게 ensemble 작게해도 ok
# 귀찮다고 바꾸지 말 것!! 
param_dict = {"N": 5, "tau":0, "perc":0, "alpha":0, "beta":0}


for i, arg in enumerate(vars(args)):
    if i>=len(param_dict):
        break
    arg_value = getattr(args, arg)
    if arg_value is not None:
        filename += f"__{arg}={arg_value}"
        param_dict[arg] = arg_value
print(filename)


N_ens = param_dict['N']
tau = param_dict['tau']
perc = param_dict['perc']
alpha = param_dict['alpha']
beta = param_dict['beta']


######################################################

avg = False; method = 'ETE'; save = True


wt_idx_list = [] # tau -> perc

for n in range(N_ens):
    wt_idx_list_n = []
    data_n = data[:, n]
    val = calc_LCH(data_n, tau=tau, avg=avg, method=method)
    min_wt = 4
    
            # label = label_traj(data_n, val, perc=perc, wt_label=1)
    label = label_traj_mod(data_n, val, perc=perc, wt_label=1, tau_pad=tau)
    wt_idx = waiting_idx(data_n, label, wt_label=1, min_wt=min_wt)
            
    N_wt, T_wt, L_wt = wt_stat(data_n, wt_idx)
    N_ft, T_ft, L_ft = ft_stat(data_n, wt_idx)
    
    # print(f'mean_wt = {T_wt.mean():.2f}', f', mean_dx_wt = {L_wt.mean():.2f}')
    # print(f'mean_ft = {T_ft.mean():.2f}' , f', mean_dx_ft = {L_ft.mean():.2f}')
    # print(f'iso D = {(L_ft**2).mean() / (T_wt.mean()+T_ft.mean())/6:.2f}', f', #_wt = {N_wt}') 
    # print(f'wt_max = {np.max(T_wt):.2f}', f', ft_max = {np.max(T_ft):.2f}', f', dx_wt_max = {np.max(L_wt):.2f}, dx_ft_max = {np.max(L_ft):.2f}')
    # print('---------------------------')

    wt_idx_list.append(wt_idx)


 
# traj id=49 import

import os

exists = os.path.exists("./data/weights_"+filename+".npy")
print(exists)   # True / False


if not exists:
    @dataclass
    class PeriodicHull3D:
        """
        Representation of a convex hull in 3D with periodic box info.
    
        Attributes
        ----------
        center : (3,) array
            Center of the hull in the base embedding (not wrapped).
        vertices : (Nv,3) array
            Vertices of the hull (single image in R^3).
        radius : float
            Bounding sphere radius (max distance from center).
        equations : (m,4) array
            Half-space representation: equations[i,:3]·x + equations[i,3] <= 0
        """
        center: np.ndarray
        vertices: np.ndarray
        radius: float
        equations: np.ndarray
    
    def build_periodic_hull_3d(points):
        """
        Build a PeriodicHull3D from raw point cloud in a 3D periodic box.
    
        Parameters
        ----------
        points : (N,3) array
            Points belonging to the local confinement (waiting state).
            They should already be in a single embedding (e.g. unwrapped traj).
    
        Returns
        -------
        hull_obj : PeriodicHull3D
        """
        points = np.asarray(points, float)
    
        # Convex hull
        ch = ConvexHull(points)
        verts = points[ch.vertices]
    
        # recentre to centroid of vertices to make size symmetric
        center = verts.mean(axis=0)
        radius = np.linalg.norm(verts - center, axis=1).max()
        equations = ch.equations.copy() # Alter: in global coordinates
    
        return PeriodicHull3D(
            center=center,
            vertices=verts,  # store centered vertices
            radius=radius,
            equations=equations,
        )
    
    def _make_strictly_interior(x, halfspaces, eps=1e-6):
        A = halfspaces[:, :3]
        b = halfspaces[:, 3]
        vals = A @ x + b   # <= 0 desired
        # Compute a "push" direction: sum of outward normals where we are close to boundary
        mask = vals > -eps
        if not np.any(mask):
            return x  # already safely inside
        n = A[mask].sum(axis=0)
        if np.linalg.norm(n) == 0:
            return x
        n = n / np.linalg.norm(n)
        # move slightly inward along -n
        return x - eps * n
    
    def _find_feasible_point(eqA, eqB, candidates=None,
                             tol=1e-9, use_lp=True):
        """
        Try to find a point strictly inside the intersection of two
        half-space systems:
    
            eq[:, :3] · x + eq[:, 3] <= 0.
    
        Parameters
        ----------
        eqA, eqB : (m,4) arrays
        candidates : list of (3,) arrays or None
            Candidate points to test first.
        tol : float
            Tolerance for 'inside' check.
        use_lp : bool
            If True, fall back to LP feasibility search if candidates fail.
    
        Returns
        -------
        interior_point : (3,) array or None
        """
        halfspaces = np.vstack([eqA, eqB])
    
        # 1) try candidate points
        if candidates is not None:
            for x in candidates:
                x = np.asarray(x, float)
                vals = halfspaces[:, :3] @ x + halfspaces[:, 3]
                if np.max(vals) <= -tol:
                    return x
    
        if not use_lp:
            return None
    
        # 2) LP fallback: find any feasible x with A x <= b
        A_ub = halfspaces[:, :3]
        b_ub = -halfspaces[:, 3]
        c = np.zeros(3)  # objective doesn't matter
    
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=[(None, None)] * 3, method="highs")
    
        if res.success:
            return _make_strictly_interior(res.x, halfspaces)
        else:
            return None
    
    def volume_intersect(eqA, eqB, candidates=None):
        """
        Volume of intersection of two convex polyhedra given by half-space systems.
        Uses robust interior-point search (candidates + LP).
        """
        # find interior point
        interior = _find_feasible_point(eqA, eqB, candidates=candidates, tol=1e-9, use_lp=True)
        if interior is None:
            return 0.0
    
        halfspaces = np.vstack([eqA, eqB])
    
        try:
            hs = HalfspaceIntersection(halfspaces, interior)
        except QhullError:
            # print("QhullError")
            return 0.0
    
        verts = hs.intersections
        if verts.shape[0] < 4:
            # print("no points")
            return 0.0
        verts = hs.intersections
        if verts.shape[0] < 4:
            return 0.0
    
        # 3) (optional) reduce degeneracy by rounding & dedup
        verts_rounded = np.unique(np.round(verts, decimals=12), axis=0)
        if verts_rounded.shape[0] < 4:
            return 0.0
    
        try:
            ch = ConvexHull(verts_rounded)
        except QhullError:
            return 0.0
            
        return float(ch.volume)
    
    def periodic_overlap_volume_pair(hullA, hullB, L):
        """
        Compute overlap volume of two convex hulls in a 3D periodic box.
    
        Parameters
        ----------
        hullA, hullB : PeriodicHull3D
            Hull representations built by build_periodic_hull_3d.
        box_length : float or array-like of length 3
    
        Returns
        -------
        vol_overlap : float
            Volume of intersection on the 3D torus.
        """
        vol_overlap = 0.0
    
        # We'll work in hullA's centered frame: x_A = x - centerA
        centerA = hullA.center; eqA = hullA.equations; rA = hullA.radius
        centerB = hullB.center; eqB_base = hullB.equations; rB = hullB.radius
    
        delta = centerB - centerA
        # integer lattice shift to bring B next to A
        shift_vec = -np.round(delta / L) * L
        centerB_img = centerB + shift_vec
        delta_min = centerB_img - centerA  # this is the min-image vector
    
        # 2) bounding-sphere check in this embedding
        if np.linalg.norm(delta_min) > rA + rB:
            return 0.0
    
        # 3) translate B's inequalities by shift_vec:
        # base hull: AB x + bB <= 0
        # image: AB (x - shift_vec) + bB <= 0  ->  AB x + (bB - AB·shift_vec) <= 0
        AB = eqB_base[:, :3]
        bB = eqB_base[:, 3]
        bB_img = bB - AB @ shift_vec
        eqB_img = np.column_stack([AB, bB_img])
        
        # 4) intersection volume in global coords
        candidates = []
    
        candidates.append(centerA); candidates.append(centerB_img)
        candidates.append(0.5 * (centerA + centerB_img))
    
        # a few points along the segment A->B
        for alpha in [0.25, 0.75]:
            candidates.append((1 - alpha) * centerA + alpha * centerB_img)
        candidates.extend(hullA.vertices); candidates.extend(hullB.vertices + shift_vec)
        vol = volume_intersect(eqA, eqB_img, candidates=candidates)
        return vol
    
    def torus_distance(c1, c2, L):
        """
        Minimal Euclidean distance between two points on a 3D torus.
        """
        c1 = np.asarray(c1, float)
        c2 = np.asarray(c2, float)
        delta = (c1-c2)
        d = delta -np.round(delta / L) * L
        return float(np.linalg.norm(d))
    
    
    L = 33.3
    
    method = 'ETE'
    numpy_save = False
    
    idx=49; shift=False
    print(f"Using data of tau={tau}, perc={perc}, N_ens={N_ens}, shift:{shift}, dcap={dcap if shift else None}")
    
    trajs = np.load('../trajs_dt1_r10_Pe200_geom50_curr_ens.npy')[:-1]
    
    wt_idx_ens_tot = wt_idx_list
    
    wt_idx_ens = []
    for i in range(N_ens):
        wt_idx_ens.append(wt_idx_ens_tot[i])
        
    #############################################################################
    from scipy.spatial import ConvexHull
    from scipy.spatial.distance import pdist
    
    
    print("importing data...")
    T = len(trajs);  meth_i = 0 ;
    # N_ens = len(wt_idx_ens);
    
    
    LCH_pnts = []; node_len = [] 
    for i in range(N_ens): 
        traj = trajs[:, i]; wt_idx = wt_idx_ens[i]; N_wt = np.shape(wt_idx)[0]
        for j in range(N_wt):
            seg = traj[wt_idx[j, 0]:wt_idx[j, 1]]
            ref = seg[0]
            disp = seg - ref; node_len.append(wt_idx[j, 1]-wt_idx[j, 0])
            if np.round(disp / L).any()>1e-10:
                print("what"); 
                raise Exception("Chop is wrong")
            # disp -= L * np.round(disp / L)
            unwrapped_seg = ref + disp 
            LCH_pnts.append(unwrapped_seg)
            
    print("data importing done!")
    
    #############################################################################
    # =========================
    # CHANGED: build non-1 point cloud
    # =========================
    from scipy.spatial import cKDTree
    
    def segments_to_mask(Tseg, wt_idx):
    
        mask = np.zeros(Tseg, dtype=bool)
        # for a, b in wt_idx.T:
        for a, b in wt_idx:
            mask[a:b] = True
        return mask
    
    non1_points = []  # wrapped coords in [0, L)
    for i in range(N_ens):
        traj = trajs[:,  i]              # (Tseg, 3)
        wt_idx = wt_idx_ens[i]        # (2, Nw)
        Tseg = traj.shape[0]
        wait_mask = segments_to_mask(Tseg, wt_idx)
        pts_non1 = traj[~wait_mask]
        # ensure wrapped (robust)
        pts_non1 = np.mod(pts_non1, L)
        non1_points.append(pts_non1)
    
    non1_points = np.concatenate(non1_points, axis=0)  # (M,3)
    print("non1_points:", non1_points.shape)
    
    
    
    #############################################################################
    def hull_volume(points):
        return ConvexHull(points).volume
    
    
    print("building hulls...")
    hulls = [build_periodic_hull_3d(pts) for pts in LCH_pnts] # hulls: list[PeriodicHull3D]
    N = len(hulls)
    print("hull building done!")
    
    #############################################################################
    
    import multiprocessing as mp
    
    # These will be set in each worker via initializer
    HULLS = None
    VOLUMES = None
    BOX_LENGTH = None
    
    
    def init_worker(hulls_, volumes_, box_length_):
        global HULLS, VOLUMES, BOX_LENGTH
        HULLS = hulls_
        VOLUMES = volumes_
        BOX_LENGTH = np.asarray(box_length_, float)
        
    def compute_weight_for_pair(pair):
        i, j = pair
        hi = HULLS[i]
        hj = HULLS[j]
    
        # fast torus cull (optional if you already did in pair generation)
        # d_t = torus_distance(hi.center, hj.center, BOX_LENGTH)
        # if d_t > hi.radius + hj.radius:
        #     return i, j, 0.0
    
        try:
            vol_overlap = periodic_overlap_volume_pair(hi, hj, BOX_LENGTH)
        except QhullError:
            # Any Qhull trouble in the geometry stack -> treat as zero overlap
            return i, j, 0.0
    
        vol_i = VOLUMES[i]
        vol_j = VOLUMES[j]
        w = vol_overlap / min(vol_i, vol_j)
    
        return i, j, w
        
    def all_pairs(N):
        """
        Yield all index pairs (i, j) with i < j.
        """
        for i in range(N):
            for j in range(i + 1, N):
                yield i, j
    
    def pairs_by_torus_overlap(hulls, box_length, safety_factor=1.0):
        """
        Yield index pairs (i, j) with i < j such that the
        torus distance between hull centers is <= safety_factor * (r_i + r_j).
    
        This uses a vectorized d_torus computation per 'i' to avoid building
        all N(N-1)/2 distances at once.
        """
        L = np.asarray(box_length, float)
        if L.ndim == 0:
            L = np.full(3, L, float)
    
        centers = np.array([h.center for h in hulls], dtype=float)   # (N,3)
        radii   = np.array([h.radius for h in hulls], dtype=float)   # (N,)
        N = len(hulls)
    
        for i in range(N):
            c_i = centers[i]              # (3,)
            r_i = radii[i]                # scalar
    
            # j > i
            c_j = centers[i+1:]           # (N-i-1,3)
            r_j = radii[i+1:]             # (N-i-1,)
    
            # minimum-image displacement
            d = c_j - c_i                 # (N-i-1,3)
            d -= L * np.round(d / L)      # apply PBC
            dist = np.linalg.norm(d, axis=1)   # (N-i-1,)
    
            # bounding-sphere cutoff
            cutoff = safety_factor * (r_i + r_j)   # (N-i-1,)
    
            mask = dist <= cutoff                 # bool mask
            js = np.nonzero(mask)[0] + (i + 1)    # original indices
    
            for j in js:
                yield i, j
    
    N = len(hulls)
    weights = np.zeros((N, N), dtype=np.float32)
    
    print("generating pairs...")
    pairs = list(pairs_by_torus_overlap(hulls, L))
    total_pairs = len(pairs)
    print("pair generating done!")
    
    #############################################################################
    
    
    print("overwrap calculating...")
    volumes = np.array([ConvexHull(h.vertices).volume for h in tqdm(hulls)])
    
    
    n_proc = mp.cpu_count()
    
    with mp.Pool(processes=n_proc,
                 initializer=init_worker,
                 initargs=(hulls, volumes, L)) as pool, \
         tqdm(total=total_pairs, desc="Pair overlaps") as pbar:
    
        for i, j, w in pool.imap_unordered(compute_weight_for_pair, pairs, chunksize=100):
            if w > 0.0:
                weights[i, j] = weights[j, i] = w
            pbar.update(1)
    
    print("overwrap calculate done!")
    
    #############################################################################
    print("applying penalties..")
    
    def build_pbc_kdtree(points_wrapped, L):
        """
        points_wrapped: (M,3) in [0,L)
        Returns:
          tree over 27-tiled points,
          tiled_ids mapping each tiled point -> original index
        """
        points_wrapped = np.asarray(points_wrapped, float)
        shifts = np.array(list(product([-1, 0, 1], repeat=3)), dtype=float) * L  # (27,3)
    
        tiled = (points_wrapped[None, :, :] + shifts[:, None, :]).reshape(-1, 3)  # (27M,3)
        # tiled_ids = np.repeat(np.arange(points_wrapped.shape[0]), 27)             # (27M,)
        tiled_ids = np.tile(np.arange(points_wrapped.shape[0]), shifts.shape[0])
    
        tree = cKDTree(tiled)
        return tree, tiled_ids
    
    def pbc_count_within_radius(tree, tiled_ids, centers_wrapped, r):
        """
        Count unique original points within radius r around each center.
        """
        centers_wrapped = np.asarray(centers_wrapped, float)
        counts = np.zeros(centers_wrapped.shape[0], dtype=np.int32)
        for k, c in enumerate(centers_wrapped):
            idxs = tree.query_ball_point(c, r)
            if len(idxs) == 0:
                counts[k] = 0
            else:
                counts[k] = np.unique(tiled_ids[idxs]).size
        return counts
    
    
    # 1) wrap hull centers to [0,L) for PBC querying
    centers_wrapped = np.mod(np.array([h.center for h in hulls], dtype=float), L)
    
    # 2) build KDTree for non-1 points (wrapped) with PBC tiling
    tree_non1, tiled_ids_non1 = build_pbc_kdtree(non1_points, L)
    
    # 3) count non-1 points within each hull's radius (proxy for "density in LCH")
    radii = np.array([h.radius for h in hulls], dtype=float)
    
    # Optional: enlarge a bit if you want "in/near LCH"
    radius_factor = 1.0  # tune (e.g., 1.2)
    counts_non1 = np.zeros(N, dtype=np.int32)
    for i in range(N):
        counts_non1[i] = pbc_count_within_radius(tree_non1, tiled_ids_non1,
                                                 centers_wrapped[i:i+1],
                                                 r=radius_factor * radii[i])[0]
    
    # 4) convert to density-like score (count / hull volume)
    #    (add eps to avoid division by zero)
    eps = 1e-12
    rho_non1 = counts_non1 / (volumes + eps)
    
    # 5) map density -> penalty factor g in (0,1]
    #    robust normalize so one crazy node doesn't kill everything
    rho_scale = np.percentile(rho_non1, 95) + eps
    rho_norm = np.clip(rho_non1 / rho_scale, 0.0, 5.0)
    
    print("beta=", beta)  # CHANGED: penalty strength (tune)
    g = np.exp(-beta * rho_norm)  # g=1 for clean nodes, ->0 for dirty nodes
    
    print(f"penalty g stats:min:{g.min():.2f}, mean:{g.mean():.2f}, max:{g.max():.2f}" )
    
    penalty = True
    if penalty:
        weights *= (g[:, None] * g[None, :])
    
    print("penalty application done!")
    #############################################################################
    print("Applying advantage...")
    
    eps = 1e-12
    len_scale = np.percentile(node_len, 90) + eps
    len_norm = np.clip(node_len / len_scale, 0.0, 5.0)
    
         # tune: 0.5 = sqrt, 1.0 = linear
    adv = (len_norm + eps)**alpha
    adv = np.clip(adv, 0.2, 5.0)   # optional safety clamp
    print("adv stats:", adv.min(), adv.mean(), adv.max())
    
    advantage = True
    if advantage:
        weights *= (adv[:, None] * adv[None, :])
    
    print("advantage application done!")
    np.save("./data/weights_"+filename+".npy", weights)
    
else: 
    weights = np.load("./data/weights_"+filename+".npy")


 


#############################################################################
#############################################################################
#############################################################################

# Prepare data (cm or cm_ens)
import pickle
import scipy.sparse as sp

L = 33.3

method_cg = 'CM'; method_chop = 'ETE'
numpy_save = False

trajs_ens = np.load('../trajs_dt1_r10_Pe200_geom50_curr_ens.npy')[:-1]

wt_idx_ens = []
for i in range(N_ens):
    wt_idx_ens.append(wt_idx_list[i])

cm_ens = []; pnts_ens = []


for m in range(N_ens):

    trajs = trajs_ens[:, m]
    wt_idx = wt_idx_ens[m]
    
    cm_temp = np.zeros((len(wt_idx), 3))
    pnts_temp = np.diff(wt_idx, axis=1).flatten()
    idx_ex = False # for exclusive end index
    
    for i in range(len(wt_idx)):

        s0 = wt_idx[i, 0]
        if idx_ex:
            e0 = wt_idx[i, 1]
        else:
            e0 = wt_idx[i, 1]+1
        # cm[i] = np.sum(trajs[s0:e0], axis = 0)/(e0-s0)   
        if method_cg == 'CM':
            cm_temp[i] = np.sum(trajs[s0:e0], axis = 0)/(e0-s0)  
    cm_ens.append(cm_temp)
    pnts_ens.append(pnts_temp)
cm = np.concatenate(cm_ens, axis=0); print(len(cm)) # whole represent particles
cut_idx = np.zeros(len(cm_ens)+1, dtype=int)
cut_idx[0] = 0

for j in range(1, len(cm_ens)):
    cut_idx[j] = cut_idx[j - 1] + len(cm_ens[j - 1])
cut_idx[-1] = len(cm)
pnts = np.concatenate(pnts_ens, axis=0) # Total points

#############################################################################


import numpy as np
import scipy.sparse as sp
from tqdm import trange
import matplotlib.pyplot as plt
import igraph as ig
import leidenalg as la

def dense_array_to_csr(W, eps=0.0, dtype=np.float32):
    W = np.asarray(W)
    n = W.shape[0]

    mask = W > eps
    rows, cols = np.nonzero(mask)
    data = W[rows, cols].astype(dtype, copy=False)

    A_csr = sp.coo_matrix((data, (rows, cols)), shape=(n, n), dtype=dtype).tocsr()
    A_csr.eliminate_zeros()
    return A_csr

def igraph_from_coo_upper(A_coo, n_vertices):
    # A_coo should contain only upper-triangular edges (i<j)
    edges = np.column_stack((A_coo.row, A_coo.col)).astype(np.int64, copy=False)

    g = ig.Graph(n=n_vertices, edges=edges, directed=False)
    g.es["weight"] = A_coo.data.astype(np.float32, copy=False)
    return g

idx=49; penalty = True; beta = 100.0; divide=False

A_csr = dense_array_to_csr(weights)


# Keep only i<j entries
A_ut = sp.triu(A_csr, k=1).tocoo()

g = igraph_from_coo_upper(A_ut, n_vertices=A_csr.shape[0])


partition = la.find_partition(
    g,
    la.RBConfigurationVertexPartition,
    weights="weight",
    resolution_parameter=1.0,
    n_iterations=-1,
    seed=0
)

labels = np.asarray(partition.membership, dtype=np.int32)
print("clusters:", labels.max() + 1)
print(f"caution! You're using divide={divide} ver.")

#############################################################################

import numpy as np
import scipy.sparse as sp

def compute_cluster_and_node_scores(A_csr: sp.csr_matrix, labels: np.ndarray):
    """
    Returns:
      cluster_W_in (total weight of edges inside C), 
      cluster_W_tot (total weight from C to outside),
      cluster_size, cluster_cohesion
      node_s_tot (total node strength), node_s_in (total weight to nodes in sampe label), node_r_in (node_in/node_s_tot)
    """
    A_csr = A_csr.tocsr()
    n = A_csr.shape[0]
    labels = labels.astype(np.int64, copy=False)

    node_s_tot = np.asarray(A_csr.sum(axis=1)).ravel()
    node_s_in = np.zeros(n, dtype=np.float64)
    indptr = A_csr.indptr; indices = A_csr.indices; data = A_csr.data
    for i in range(n):
        start, end = indptr[i], indptr[i+1]
        nbrs = indices[start:end]
        w = data[start:end]
        same = (labels[nbrs] == labels[i])
        node_s_in[i] = w[same].sum()
    node_r_in = np.divide(node_s_in, node_s_tot, out=np.zeros_like(node_s_in), where=(node_s_tot > 0))

    # cluster aggregates
    k = labels.max() + 1
    cluster_size = np.bincount(labels, minlength=k)

    # Sum of node internal strengths counts each undirected internal edge twice (i->j and j->i)
    cluster_W_in_2x = np.bincount(labels, weights=node_s_in, minlength=k)  # 2 * W_in
    cluster_W_tot = np.bincount(labels, weights=node_s_tot, minlength=k)   # W_tot (counts each undirected edge twice overall, but that's consistent)

    # Define cohesion using these consistent "double-counted" totals; ratio is invariant.
    cluster_cohesion = np.divide(cluster_W_in_2x, cluster_W_tot, out=np.zeros_like(cluster_W_in_2x), where=(cluster_W_tot > 0))

    return (cluster_W_in_2x, cluster_W_tot, cluster_size, cluster_cohesion, node_s_tot, node_s_in, node_r_in) # return (cluster_W_in_2x, cluster_W_tot, cluster_size, cluster_cohesion, node_s_tot, node_s_in, node_r_in)
    
def label_noise(labels, cluster_size, cluster_cohesion, node_s_tot, node_r_in, min_size=10,min_cohesion=0.6, s_min=0.0, r_min=0.5):
    
    labels = labels.copy()
    noise_clusters = np.where((cluster_size < min_size) | (cluster_cohesion < min_cohesion))[0]
    is_noise = np.isin(labels, noise_clusters)

    is_noise |= (node_s_tot < s_min)
    is_noise |= (node_r_in < r_min)

    labels[is_noise] = -1
    return labels # return labels

def count_pnts(labels, pnts):
    labels = labels.astype(np.int64, copy=False)
    n_node = np.unique(labels)
    cluster_pnts = np.zeros(len(n_node))
    for i, n_pt in enumerate(tqdm(pnts)):
        cluster_pnts[labels[i]] += n_pt 
    return cluster_pnts
    

(cluster_W_in_2x, cluster_W_tot, cluster_size, cluster_cohesion, node_s_tot, node_s_in, node_r_in) = compute_cluster_and_node_scores(A_csr, labels)
# cluster_pnts = count_pnts(labels, pnts)


 


#############################################################################
#############################################################################
#############################################################################

# functions for extraction

###### Extract x_node & statistics #######
def wrap_box(x, L):
    return x % L
def periodic_mean_1d(x, L):
    ang = (2*np.pi/L) * (x % L)
    z = np.exp(1j * ang).mean()
    return (np.angle(z) % (2*np.pi)) * (L/(2*np.pi)) 
def periodic_centroid(points, L):
    return np.array([periodic_mean_1d(points[:, k], L) for k in range(points.shape[1])])
def node_image_index(node_base, x, L):
    return -np.round((node_base-x) / L).astype(int)


###### Refine statistics for simulations #######
def refine(jump_stat, n_lim = 0): # wt 갯수가 n_lim보다 작은 stat은 out & ft mean
    remove_idx = [ ]
    for i in range(len(jump_stat)):
        if len(jump_stat[i][2])< n_lim:
            remove_idx.append(i)
    
    new_jump_temp = [x for i, x in enumerate(jump_stat) if i not in remove_idx]     # jump_stat 형식: (label_n[pre], label_n[i], box_n_ed-box_n_st (3D), wt, ft)
    new_jump = []
    for i in range(len(new_jump_temp)):
        new_stat = (new_jump_temp[i][0], new_jump_temp[i][1], new_jump_temp[i][2], new_jump_temp[i][3]) # -> 형식 자체는 new_jump=jump_stat
        new_jump.append(new_stat)
    return new_jump
    
def jump_index(new_jump, n_node):  # jump_stat의 index 중 start node가 i인 jump가 시작되는 index
    jump_idx = np.zeros(n_node)
    st_node = np.zeros(len(new_jump))

    for i in range(len(new_jump)):
        st_node[i] = new_jump[i][0][0]
    cp = np.where(np.diff(st_node)!=0)[0] + 1
    if len(cp)!=n_node-1:
        print('something wrong')
        return -1
    jump_idx[1:] = cp
    return jump_idx

def wt_ij_mean(new_jump, jump_idx, n_node): # i->j jump의 wt 평균
    wt_avg = np.zeros(len(new_jump))
    for i in range(len(new_jump)):
        wt_avg[i] = new_jump[i][2].mean()
    return wt_avg
    
def ft_ij_mean(new_jump, jump_idx, n_node=19): # i->j jump의 ft 평균
    ft_avg = np.zeros(len(new_jump))
    for i in range(len(new_jump)):
        ft_avg[i] = new_jump[i][3].mean() 
    return ft_avg

def wt_tot_mean(new_jump, jump_idx, method, n_node): # 각 node 당 waiting time avg (exponential fitting?); [s_node]: wt_avg
    wt_tot_avg = np.zeros(n_node)
    if method in ('CTMC1', 'alter2_1', 'alter2_2', 'alter2_3'):
        for i in range(n_node):
            si = int(jump_idx[i])
            ei = int(jump_idx[i+1]) if i<n_node-1 else len(new_jump)
            wt_sum_temp = 0
            wt_N_temp = 0
            for j in range(si, ei):
                wt_sum_temp += (new_jump[j][2]).sum() # Alter
                wt_N_temp += len(new_jump[j][2])
            wt_tot_avg[i] = wt_sum_temp/wt_N_temp
        return wt_tot_avg
    elif method in ('CTMC1_1', 'alter2_1_1', 'alter2_2_1', 'alter2_3_1'):
        for i in range(n_node):
            si = int(jump_idx[i])
            ei = int(jump_idx[i+1]) if i<n_node-1 else len(new_jump)
            wt_tot_avg[i] = 0
            for j in range(si, ei):
                wt_tot_avg[i] += (new_jump[j][2]).mean() # Alter
        return wt_tot_avg
        
def ft_tot_mean(new_jump, jump_idx, method, n_node): # 각 node 당 flight time avg (exponential fitting?); [s_node]: ft_avg
    ft_tot_avg = np.zeros(n_node)
    if method in ('CTMC1', 'alter2_1', 'alter2_2', 'alter2_3'):
        for i in range(n_node):
            si = int(jump_idx[i])
            ei = int(jump_idx[i+1]) if i<n_node-1 else len(new_jump)
            ft_sum_temp = 0
            ft_N_temp = 0
            for j in range(si, ei):
                ft_sum_temp += (new_jump[j][3]).sum() # Alter
                ft_N_temp += len(new_jump[j][3])
            ft_tot_avg[i] = ft_sum_temp/ft_N_temp
        return ft_tot_avg
    elif method in ('CTMC1_1', 'alter2_1_1', 'alter2_2_1', 'alter2_3_1'):
        for i in range(n_node):
            si = int(jump_idx[i])
            ei = int(jump_idx[i+1]) if i<n_node-1 else len(new_jump)
            ft_tot_avg[i] = 0
            for j in range(si, ei):
                ft_tot_avg[i] += (new_jump[j][3]).mean() # Alter
        return ft_tot_avg
    else:
        raise Exception("no such method")
        return -1

def rate_sum(new_jump, jump_idx, method, n_node): # 각 node 당 rate sum (필요한 경우만)
    r_sum = np.zeros(n_node)
    for i in range(n_node):
        si = int(jump_idx[i])
        ei = int(jump_idx[i+1]) if i<n_node-1 else len(new_jump)
        r = 0
        for j in range(si, ei):
            if method == 'CTMC2':
                r += 1/((new_jump[j][2]).mean()+(new_jump[j][3]).mean())
            else:
                raise Exception("no such method")
        r_sum[i] = r
    return r_sum
    
def jump_prob(new_jump, jump_idx, method, n_node): # 각 node 당 jump의 probability; [s_node]: array of p 
    p_j = [ ]
    for i in range(n_node):
        si = int(jump_idx[i])
        ei = int(jump_idx[i+1]) if i<n_node-1 else len(new_jump)
        p_j_temp = np.zeros(ei-si)
        for j in range(si, ei):
            if method in ('CTMC1', 'CTMC1_1', 'alter1', 'alter2_1', 'alter2_1_1', 'alter2_2', 'alter2_3', 'alter2_3_1'): # p~N_ij
                p_j_temp[j-si] = len(new_jump[j][2])
            elif method == 'CTMC2': # p~p~ 1/<tau_ij> & wt+ft
                p_j_temp[j-si] =  1/((new_jump[j][2]).mean()+(new_jump[j][3]).mean())
            else:
                raise Exception("no such method")
        p_j_temp /= np.sum(p_j_temp)
        p_j.append(p_j_temp)
    return p_j
    
def jump_dx(new_jump, jump_idx, x_node, n_node): # 
    disp_jump = np.zeros((len(new_jump), 3))
    for i in range(len(new_jump)):
        disp_jump[i] =  new_jump[i][1][0] 
    return disp_jump   
    
def jump_node(new_jump, jump_idx, n_node=19): # 각 node 당 가능한 jump node
    node_jump = np.zeros(len(new_jump))
    for i in range(len(new_jump)):
        node_jump[i] = new_jump[i][0][1]
    return node_jump
    
def TAEAMSD_log(x, T, n_time, tLag_min=500): 
    trajs = cp.asarray(x.copy()); form = cp.shape(trajs)
    t = (np.logspace(np.log10(tLag_min), np.log10(T), n_time)).astype(int)
    msd = cp.zeros((n_time, form[1], 3), dtype=cp.float64) 
    for i, tLag in enumerate(t):
        d = trajs[tLag::,:, :] - trajs[:-tLag:, :, :]
        msd[i] = (d**2).mean(axis = 0)
    return t, msd.get()

import numpy as np

def _autocorr_fft(x):
    """
    Unnormalized autocorrelation using FFT.
    x: (T,) array
    returns: C[tau] = sum_{t=0}^{T-tau-1} x[t+tau] x[t]
    """
    T = len(x)
    f = np.fft.fft(x, n=2*T)
    ac = np.fft.ifft(f * np.conj(f)).real[:T]  
    return ac

def TAEAMSD_log_fft(x, T, n_time=1000, tLag_min=500):
    """
    FFT-accelerated version of TAEAMSD_log
    Parameters
    ----------
    x : array, shape (T, N_ens, 3)
    T : int
        total trajectory length
    n_time : int
        number of logarithmic lag points
    tLag_min : int
        minimum lag
    Returns
    -------
    t : (n_time,) array of lag times
    msd : (n_time, N_ens, 3) array
    """
    trajs = np.asarray(x)
    T_traj, N_ens, dim = trajs.shape
    assert dim == 3

    t = np.logspace(np.log10(tLag_min), np.log10(T), n_time).astype(int)
    msd = np.zeros((n_time, N_ens, 3), dtype=np.float64)

    for e in range(N_ens):
        for d in range(3):
            x_ed = trajs[:, e, d]

            # autocorrelation term
            C = _autocorr_fft(x_ed)

            # cumulative sum of x^2 for fast windowed averages
            x2 = x_ed**2
            S2 = np.concatenate([[0.0], np.cumsum(x2)])

            for i, tau in enumerate(t):
                n = T_traj - tau
                if n <= 0:
                    continue
                mean_x2_t     = (S2[n]     - S2[0])     / n
                mean_x2_ttau  = (S2[T_traj] - S2[tau]) / n
                mean_xtxtau   = C[tau] / n

                msd[i, e, d] = mean_x2_t + mean_x2_ttau - 2.0 * mean_xtxtau

    return t, msd

def regularize(positions, times, T):
    pos_r = np.zeros((T,3))
    for idx in range(len(times)-1):
        s0 = int(np.ceil(times[idx]))
        e0 = int(np.ceil(times[idx+1]))
        # print(s0, e0)
        pos_r[s0:e0] = positions[idx]
    s_end = int(np.ceil(times[idx+1]))
    pos_r[s_end:] = positions[idx+1]
    return pos_r

#          | sep  |    p_ij    | r_ij or r_tot 
#----------|-------|------------|--------------------------
#    CTMC1 | ft+wt | N_ij       | r_tot ~ 1/(<wt_tot>+<ft_tot>)
#----------|-------|------------|--------------------------
#    CTMC2 | ft+wt | 1/<tau_ij> | r_tot ~ sum [1/(<wt_ij>+<ft_ij>)]
#----------|-------|------------|--------------------------
#   alter1 | ft+wt | N_ij       | r_ij ~ 1/(<wt_ij>+<ft_ij>) 
#----------|-------|------------|--------------------------
# alter2-1 | ft/wt | N_ij       | r_wt_tot ~ 1/<wt_tot>, r_ft_ij ~ 1/<ft_ij> 
#----------|-------|------------|--------------------------
# alter2-2 | ft/wt | N_ij       | r_ft_ij ~ 1/<wt_ij>, r_ft_ij ~ 1/<ft_ij> 
#----------|-------|------------|--------------------------
# alter2-3 | ft/wt | N_ij       | r_wt_tot ~ 1/<wt_tot>, r_ft_tot ~ 1/<ft_tot>  


def simulate_CTMC1(jump_idx, wt_tot_avg, ft_tot_avg, p_j, node_jump, disp_jump, n_jump, t_end = 100000, node_init = 4, randint = 0): # ft+wt // p~N_ij // r_tot ~ 1/<tau_i>, <tau_i> = <wt_tot>+<ft_tot> or <tau_i> = \sum <wt_mean_i>+<ft_mean_i>
    traj = []; traj.append(np.asarray([0.0,0.0,0.0]))
    node = []; node.append(node_init)
    time = []; time.append(0.0)
    t = time[0]; n = node[0]; x = traj[0].copy()
    rand = np.random.RandomState(randint)
    while (1):
        s_idx = jump_idx[n]
        ch = int(rand.choice(len(p_j[n]), p = p_j[n]))
        idx = int(s_idx + ch); pr = p_j[n][ch] 
        n_new = node_jump[idx]; dx = disp_jump[idx]
        dt = rand.exponential(wt_tot_avg[n]+ft_tot_avg[n])
        n = n_new; x += dx; t = t+dt
        if t > t_end: 
            break
        node.append(n); traj.append(x.copy()); time.append(t)
    return traj, node, time

def simulate_CTMC2(jump_idx, rate_sum, p_j, node_jump, disp_jump, n_jump, t_end = 100000, node_init = 4, randint = 0): # ft+wt // p~ 1/<tau_ij> // r_tot ~ \sum 1/<tau_ij>
    traj = []; traj.append(np.asarray([0.0,0.0,0.0]))
    node = []; node.append(node_init)
    time = []; time.append(0.0)
    t = time[0]; n = node[0]; x = traj[0].copy()
    rand = np.random.RandomState(randint)
    while (1):
        s_idx = jump_idx[n]
        ch = int(rand.choice(len(p_j[n]), p = p_j[n]))
        idx = int(s_idx + ch); pr = p_j[n][ch] 
        n_new = node_jump[idx]; dx = disp_jump[idx]
        dt = rand.exponential(1/rate_sum[n])
        n = n_new; x += dx; t = t+dt
        if t > t_end: 
            break
        node.append(n); traj.append(x.copy()); time.append(t)
    return traj, node, time

# alter: non-CTMC
def simulate_alter1(jump_idx, wt_mean, ft_mean, p_j, node_jump, disp_jump, n_jump, t_end = 100000, node_init = 4, randint = 0): # ft+wt // p~N_ij // r_ij ~ 1/<tau_ij> 
    traj = []; traj.append(np.asarray([0.0,0.0,0.0]))
    node = []; node.append(node_init)
    time = []; time.append(0.0)
    t = time[0]; n = node[0]; x = traj[0].copy()
    rand = np.random.RandomState(randint)
    while (1):
        s_idx = jump_idx[n]
        ch = int(rand.choice(len(p_j[n]), p = p_j[n]))
        idx = int(s_idx + ch); pr = p_j[n][ch] 
        n_new = node_jump[idx]; dx = disp_jump[idx]
        dt = rand.exponential(wt_mean[idx]+ft_mean[idx])
        n = n_new; x += dx; t = t+dt
        if t > t_end: 
            break
        node.append(n); traj.append(x.copy()); time.append(t)
    return traj, node, time

def simulate_alter2_1(jump_idx, wt_tot_avg, ft_mean, p_j, node_jump, disp_jump, n_jump, t_end = 100000, node_init = 4, randint = 0): # wt: 1/<tau_i>, ft: 1/<ft_ij>; for  // p~N_ij // r_ij ~ 1/<tau_ij> 
    traj = []; traj.append(np.asarray([0.0,0.0,0.0]))
    node = []; node.append(node_init)
    time = []; time.append(0.0)
    t = time[0]; n = node[0]; x = traj[0].copy()
    rand = np.random.RandomState(randint)
    while (1):
        s_idx = jump_idx[n]
        ch = int(rand.choice(len(p_j[n]), p = p_j[n]))
        idx = int(s_idx + ch); pr = p_j[n][ch] 
        n_new = node_jump[idx]; dx = disp_jump[idx]
        dt_wt = rand.exponential(wt_tot_avg[n])
        dt_ft = rand.exponential(ft_mean[idx])
        n = n_new; x += dx; t = t+dt_wt+dt_ft
        if t > t_end: 
            break
        node.append(n); traj.append(x.copy()); time.append(t)
    return traj, node, time

def simulate_alter2_2(jump_idx, wt_mean, ft_mean, p_j, node_jump, disp_jump, n_jump, t_end = 100000, node_init = 4, randint = 0): # wt: 1/<tau_ij>, ft: 1/<ft_ij> // p~N_ij // r_ij ~ 1/<tau_ij> 
    traj = []; traj.append(np.asarray([0.0,0.0,0.0]))
    node = []; node.append(node_init)
    time = []; time.append(0.0)
    t = time[0]; n = node[0]; x = traj[0].copy()
    rand = np.random.RandomState(randint)
    while (1):
        s_idx = jump_idx[n]
        ch = int(rand.choice(len(p_j[n]), p = p_j[n]))
        idx = int(s_idx + ch); pr = p_j[n][ch] 
        n_new = node_jump[idx]; dx = disp_jump[idx]
        dt_wt = rand.exponential(wt_mean[idx])
        dt_ft = rand.exponential(ft_mean[idx])
        n = n_new; x += dx; t = t+dt_wt+dt_ft
        if t > t_end: 
            break
        node.append(n); traj.append(x.copy()); time.append(t)
    return traj, node, time

def simulate_alter2_3(jump_idx, wt_tot_avg, ft_tot_avg, p_j, node_jump, disp_jump, n_jump, t_end = 100000, node_init = 4, randint = 0): # wt: 1/<tau_ij>, ft: 1/<ft_ij> // p~N_ij // r_ij ~ 1/<tau_ij> 
    traj = []; traj.append(np.asarray([0.0,0.0,0.0]))
    node = []; node.append(node_init)
    time = []; time.append(0.0)
    t = time[0]; n = node[0]; x = traj[0].copy()
    rand = np.random.RandomState(randint)
    while (1):
        s_idx = jump_idx[n]
        ch = int(rand.choice(len(p_j[n]), p = p_j[n]))
        idx = int(s_idx + ch); pr = p_j[n][ch] 
        n_new = node_jump[idx]; dx = disp_jump[idx]
        dt_wt = rand.exponential(wt_tot_avg[n])
        dt_ft = rand.exponential(ft_tot_avg[n])
        n = n_new; x += dx; t = t+dt_wt+dt_ft
        if t > t_end: 
            break
        node.append(n); traj.append(x.copy()); time.append(t)
    return traj, node, time



trajs_data = np.load('../trajs_dt1_r10_Pe200_geom50_curr_ens.npy')[:-1, :N_ens] # id=49
tLags, MSD_data = TAEAMSD_log_fft(trajs_data, T, n_time=1000, tLag_min=1000)
msd_data = MSD_data.mean(axis=(1,2))




# Cutoff

def cutoff_from_cluster_count(sizes, n_min, n_max):
    sizes = np.asarray(sizes)

    N = len(sizes)
    if n_max >= N:
        raise ValueError("n_max exceeds number of clusters")

    c_max = sizes[n_min-1]
    c_min = sizes[n_max]
    cutoffs = sizes[n_min-1:n_max]
    cutoffs = np.unique(np.rint(cutoffs).astype(int))

    return cutoffs, (c_min, c_max)

n_min = 12
n_max = 50

min_size_arr, _ = cutoff_from_cluster_count(cluster_size, n_min, n_max,) 

method_arr = ['CTMC1', 'alter1', 'alter2_1',  'alter2_2', 'alter2_3']
D_ratio_arr = np.zeros((len(min_size_arr), len(method_arr)))
print('Preparing simulations...', min_size_arr, method_arr)

# Extraction
for ic, min_size in enumerate(min_size_arr):

    save_label = False; all_coord_plot = True; each_coord_plot = True
    
    rigid_merge = False; rm_param = tau; n_lim = 0 # --------- set rm_param
    T = 100000; base_seed=0
    mask = (cluster_size[labels] >= min_size); labels_rep = labels.copy( )
    labels_rep[~mask] = -1; nodes_arr = np.unique(labels_rep)

    ########## Derive n_node & x_node ############
    
    label = labels_rep
    unique_label = np.unique(label)
    clusters = unique_label[unique_label >= 0]
    n_node = len(clusters); x_node = np.zeros((n_node, 3))    
    for k, cl in enumerate(clusters):                   # <-- only real clusters
        pts = cm[label == cl]
        if len(pts) > 0:
            x_node[k] = periodic_centroid(pts, L)
    if np.any((x_node < 0) | (x_node >= L)):
        print("re-normalize it to 0~L")
        x_node %= L

    ########## Extract statistics ############
    jump_counts = np.zeros(N_ens, dtype=int); merge_counts = np.zeros(N_ens, dtype=int)
    jump = []; wt_new = []; label_new = [] # collection of all jumps
    for n in range(N_ens):
        wt_new_n = []; label_new_n = []
        label_n = (label[cut_idx[n]:cut_idx[n+1]].copy()).astype(int)
        cm_n = cm_ens[n]
        nn_n = np.flatnonzero(label_n >= 0) # NO-noise의 경우, 요건 그냥 전체 idx
        wt_idx_n = wt_idx_ens[n] # [T, 2] ---- changed for single case
        
        pre = nn_n[0]; nn_pre = nn_n[0]
        for i in nn_n[1:]:
            wt_temp = np.zeros(2); wt_temp[0] = wt_idx_n[pre, 0]
            box_n_st = node_image_index(x_node[label_n[pre]], cm_n[pre], L)
            box_n_ed = node_image_index(x_node[label_n[i]], cm_n[i], L)
            x_st = x_node[label_n[pre]] + box_n_st * L
            x_ed = x_node[label_n[i]] + box_n_ed * L
            ft_vec = x_ed-x_st

            if rigid_merge:
                if label_n[pre]==label_n[i] and np.all(box_n_ed-box_n_st==0) and (wt_idx_n[i, 0]-wt_idx_n[nn_pre, 1])<rm_param: # Merge
                    nn_pre = i
                    merge_counts[n] += 1 
                    continue
            else:
                if label_n[pre]==label_n[i] and np.all(box_n_ed-box_n_st==0): # Merge
                    nn_pre = i
                    merge_counts[n] += 1 
                    continue
                
            wt = wt_idx_n[nn_pre, 1] - wt_idx_n[pre, 0] 
            ft = wt_idx_n[i, 0]-wt_idx_n[nn_pre, 1] 
            wt_temp[1] = wt_idx_n[nn_pre, 1]
            wt_new_n.append(wt_temp)
            label_new_n.append(label_n[nn_pre])
            state = ((label_n[pre], label_n[i], box_n_ed-box_n_st), wt, ft, ft_vec)
            jump.append(state)
            pre = i; nn_pre = i
            jump_counts[n] += 1
        if save_label:
            wt_new_n = np.asarray(wt_new_n); label_new_n = np.asarray(label_new_n)
            wt_new.append(wt_new_n); label_new.append(label_new_n)
    
    if save_label:
        with open(f'clustered_wt_id={idx}_tau={tau}_perc={perc}_N_ens={N_ens}_shifted={shift}.pkl', 'wb') as f:
            pickle.dump(wt_new, f)
        with open(f'clustered_label={idx}_tau={tau}_perc={perc}_N_ens={N_ens}_shifted={shift}.pkl', 'wb') as f:
            pickle.dump(label_new, f)
    
    # jump 형식: ((label_n[pre], label_n[i], box_n_ed-box_n_st), wt, ft, ft_vec)
    
    box = np.zeros((len(jump), 5)) # collection of all jumps (jump info)
    for i, state in enumerate(jump):
        start, end, n_box = state[0]          # unpack (start, end, n_box_vector)
        box[i, 0] = start
        box[i, 1] = end
        box[i, 2:] = n_box    
    # print("box done; ", 'stat=', len(box),', unique stat=', len(np.unique(box, axis = 0)))
    
    jump_choice = np.unique(box, axis = 0) # classified collection of jumps
    jump_stat = [] 
    for i in range(len(jump_choice)): 
        idx = np.where((box == jump_choice[i]).all(axis = 1))[0]
        wt = []
        ft = []
        for j in range(len(idx)): 
            wt.append(jump[idx[j]][1])
            ft.append(jump[idx[j]][2])
        disp = jump[idx[0]][3]
        dr = np.linalg.norm(disp)
    
        stat = (jump_choice[i].astype(int), (disp, dr), np.asarray(wt), np.asarray(ft))
    
        jump_stat.append(stat)    
    print(f"Simulation with data of tau={tau}, perc={perc}, N_ens={N_ens}, min_size={min_size}, rigid_merge:{rigid_merge}, rm_param={rm_param if rigid_merge else None}")
    
    for im, method_sim in enumerate(method_arr):
        print('[----------------------------------------------------------------------------------------------------]')
        print(f'Simulation start(method={method_sim}); # of nodes = {n_node}, tau={tau}, perc={perc}, N_ens={N_ens}, a:{alpha}, b:{beta}') 
        
        ########################## Simul #############################
    
        N_ens_sim = 1000; T_sim = T; n_init = 3
        trajs = []; times = []; nodes = []; node_n = []; nodes_len = []; nodes_len_data = jump_counts
        
        new_jump = refine(jump_stat, n_lim = n_lim)
        jump_idx = jump_index(new_jump, n_node) 
        node_jump = jump_node(new_jump, jump_idx, n_node).astype(int)
        disp_jump = jump_dx(new_jump, jump_idx, x_node, n_node)
        n_jump = np.diff(np.append(jump_idx, len(new_jump))).astype(int)
        master_rng = np.random.default_rng(base_seed) 
        seeds = master_rng.integers(0, 2**32-1, size=N_ens_sim, dtype=np.uint32)       
        
        if method_sim=='CTMC1':
            wt_tot_avg = wt_tot_mean(new_jump, jump_idx, method_sim, n_node)
            ft_tot_avg = ft_tot_mean(new_jump, jump_idx, method_sim, n_node)
            p_j = jump_prob(new_jump, jump_idx, method_sim, n_node)
            for i in range(N_ens_sim):
                traj, node, time = simulate_CTMC1(jump_idx, wt_tot_avg, ft_tot_avg, p_j, node_jump, disp_jump, n_jump, t_end = T_sim, node_init = 4, randint = int(seeds[i]))
                trajs.append(np.vstack(traj)); times.append(np.asarray(time)); nodes.append(np.asarray(node)); nodes_len.append(len(node)); node_n.append(len(np.unique(node)))       
    
            
        elif method_sim=='CTMC2':
            r_sum = rate_sum(new_jump, jump_idx, method_sim, n_node)  
            p_j = jump_prob(new_jump, jump_idx, method_sim, n_node)
            for i in range(N_ens_sim):
                traj, node, time = simulate_CTMC2(jump_idx, r_sum, p_j, node_jump, disp_jump, n_jump, t_end = T_sim, node_init = 4, randint = int(seeds[i]))
                trajs.append(np.vstack(traj)); times.append(np.asarray(time)); nodes.append(np.asarray(node)); nodes_len.append(len(node)); node_n.append(len(np.unique(node)))   
    
            
        elif method_sim=='alter1':
            wt_mean = wt_ij_mean(new_jump, jump_idx, n_node)
            ft_mean = ft_ij_mean(new_jump, jump_idx, n_node)
            p_j = jump_prob(new_jump, jump_idx, method_sim, n_node)
            for i in range(N_ens_sim):
                traj, node, time = simulate_alter1(jump_idx, wt_mean, ft_mean, p_j, node_jump, disp_jump, n_jump, t_end = T_sim, node_init = 4, randint = int(seeds[i]))
                trajs.append(np.vstack(traj)); times.append(np.asarray(time)); nodes.append(np.asarray(node)); nodes_len.append(len(node)); node_n.append(len(np.unique(node)))   
        
            
        elif method_sim=='alter2_1':
            wt_tot_avg = wt_tot_mean(new_jump, jump_idx, method_sim, n_node)
            ft_mean = ft_ij_mean(new_jump, jump_idx, n_node)
            p_j = jump_prob(new_jump, jump_idx, method_sim, n_node)
            for i in range(N_ens_sim):
                traj, node, time = simulate_alter2_1(jump_idx, wt_tot_avg, ft_mean, p_j, node_jump, disp_jump, n_jump, t_end = T_sim, node_init = 4, randint = int(seeds[i]))
                trajs.append(np.vstack(traj)); times.append(np.asarray(time)); nodes.append(np.asarray(node)); nodes_len.append(len(node)); node_n.append(len(np.unique(node)))   
    
            
        elif method_sim=='alter2_2':
            wt_mean = wt_ij_mean(new_jump, jump_idx, n_node)
            ft_mean = ft_ij_mean(new_jump, jump_idx, n_node)
            p_j = jump_prob(new_jump, jump_idx, method_sim, n_node)
            for i in range(N_ens_sim):
                traj, node, time = simulate_alter2_2(jump_idx, wt_mean, ft_mean, p_j, node_jump, disp_jump, n_jump, t_end = T_sim, node_init = 4, randint = int(seeds[i]))
                trajs.append(np.vstack(traj)); times.append(np.asarray(time)); nodes.append(np.asarray(node)); nodes_len.append(len(node)); node_n.append(len(np.unique(node)))    
    
        
        elif method_sim=='alter2_3':
            wt_tot_avg = wt_tot_mean(new_jump, jump_idx, method_sim, n_node)
            ft_tot_avg = ft_tot_mean(new_jump, jump_idx, method_sim, n_node)
            p_j = jump_prob(new_jump, jump_idx, method_sim, n_node)
            for i in range(N_ens_sim):
                traj, node, time = simulate_alter2_3(jump_idx, wt_tot_avg, ft_tot_avg, p_j, node_jump, disp_jump, n_jump, t_end = T_sim, node_init = 4, randint = int(seeds[i]))
                trajs.append(np.vstack(traj)); times.append(np.asarray(time)); nodes.append(np.asarray(node)); nodes_len.append(len(node)); node_n.append(len(np.unique(node)))       
    
        
        print(f'Simulation done! merged by clustering: {merge_counts.mean()}')    
        print(f'method_sim: {method_sim} || average jumps (data): {nodes_len_data.mean()}, average jumps (sim): {(np.asarray(nodes_len)).mean()}')
        print(f'total nodes: {n_node}, average nodes (sim): {(np.asarray(node_n)).mean()}')    
    
    
        ################## MSD ################### 
        
        x = np.zeros((T_sim, N_ens_sim, 3)); 
        for i in range(N_ens_sim):
            x[:, i, :] = regularize(trajs[i], times[i], T_sim)
        
     
        # tLags, MSD_sim = TAEAMSD_log(x, T_sim, n_time=1000, tLag_min=1000)
        tLags, MSD_sim = TAEAMSD_log_fft(x, T_sim, n_time=1000, tLag_min=1000)
        msd_sim = MSD_sim.mean(axis=(1,2)); msd_data = MSD_data.mean(axis=(1,2))
        D_ratio_arr[ic, im] = msd_sim[0]/msd_data[0]
        
        if all_coord_plot:
            plt.figure()
            plt.plot(tLags[:-1], msd_sim[:-1], color='blue')
            plt.plot(tLags[:-1], msd_data[:-1], '--', color='red',  label = 'data')
            plt.plot(tLags, tLags* (msd_sim[0]/tLags[0]), '--', color='blue', lw = 0.8, label = 'linear')
            plt.plot(tLags, tLags* (msd_data[0]/tLags[0]), '--', color='red', lw = 0.8)
            plt.title(f"{method_sim}, tau={tau}, perc={perc}, N_ens={N_ens}, min_wt={min_wt}, b={beta}, thresh={min_size}; node={n_node}"+f', method={method_sim}, min_size={min_size}')
            plt.ylabel("MSD")
            plt.xlabel(r"$\Delta t$")
            plt.xscale('log')
            plt.yscale('log')
            plt.legend()
            plt.savefig('./result/'+'MSD_'+filename+f'__method={method_sim}'+f'__min_size={min_size}'+f'__node={n_node}__D_ratio={D_ratio_arr[ic, im]:.3f}'+'.png') 
            plt.clf()   # clear the current figure
            plt.close() # closes the current figure
            
        if each_coord_plot:
            plt.figure()
            msd_data_x = MSD_data.mean(axis=(1)); msd_sim_x = MSD_sim.mean(axis=(1))
            plt.plot(tLags[:-1], msd_sim_x[:-1, 0], color='red', label = 'x')
            plt.plot(tLags[:-1], msd_sim_x[:-1, 1], color='blue', label = 'y')
            plt.plot(tLags[:-1], msd_sim_x[:-1, 2], color='green', label = 'z')
            plt.plot(tLags[:-1], msd_data_x[:-1, 0], '--', color='red',  label = 'data')
            plt.plot(tLags[:-1], msd_data_x[:-1, 1], '--', color='blue')
            plt.plot(tLags[:-1], msd_data_x[:-1, 2], '--', color='green')
            plt.title(f"{method_sim}, tau={tau}, perc={perc}, N_ens={N_ens}, min_wt={min_wt}, b={beta}, thresh={min_size}; node={n_node}"+f', method={method_sim}, min_size={min_size}')
            plt.ylabel("MSD")
            plt.xlabel(r"$\Delta t$")
            plt.xscale('log')
            plt.yscale('log')
            plt.legend()
            plt.savefig('./result/'+'MSD_coord_'+filename+f'__method={method_sim}'+f'__min_size={min_size}__node={n_node}__D_ratio={D_ratio_arr[ic, im]:.3f}'+'.png') 
            plt.clf()   # clear the current figure
            plt.close() # closes the current figure
            
        print('MSD_'+filename+f'__method={method_sim}: ' + f'D_sim/D_data: {D_ratio_arr[ic, im]}')
    print('[----------------------------------------------------------------------------------------------------]')
    
print("Done!")

