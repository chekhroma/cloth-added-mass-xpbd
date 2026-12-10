# GPU XPBD cloth solver
from __future__ import annotations

import time

import numpy as np

from .env import init_warp
from .mesh import Scene, vertex_face_csr
from .params import Kappa, build_arrays, per_copy

wp = init_warp()
from . import kernels as K

class XPBDSolver:
    def __init__(self, scene: Scene, kappa: Kappa, material, device="cuda:0", use_graph=True):
        self.sc, self.kappa, self.device = scene, kappa, device
        self.mats = per_copy(material, scene.copies)
        A = build_arrays(scene, self.mats, np.float32)
        self.A = A
        n = scene.n
        T = scene.topo
        d = device
        self.x = wp.array(scene.v0, dtype=wp.vec3, device=d)
        self.old = wp.zeros(n, dtype=wp.vec3, device=d)
        self.velocity = wp.zeros(n, dtype=wp.vec3, device=d)
        self.targets = wp.array(scene.v0, dtype=wp.vec3, device=d)
        self.invmass = wp.array(A["invmass"], dtype=float, device=d)
        self.gscale = wp.array(A["gscale"], dtype=float, device=d)
        self.drag_lin = wp.array(A["drag_lin"], dtype=float, device=d)
        self.drag_quad = wp.array(A["drag_quad"], dtype=float, device=d)
        self.normals = wp.zeros(n, dtype=wp.vec3, device=d)
        self.gravity = wp.vec3(0.0, -float(A["g"]), 0.0)
        self.damping = float(A["damping"])
        self.drag_on = int(A["drag_on"])
        self.faces = wp.array(scene.faces, dtype=wp.vec3i, device=d)
        off, fo = vertex_face_csr(scene.faces, n)
        self.vf_off = wp.array(off, dtype=int, device=d)
        self.vf_faces = wp.array(fo, dtype=int, device=d)
        self.edges = wp.array(T.edges, dtype=wp.vec2i, device=d)
        self.rest = wp.array(T.rest, dtype=float, device=d)
        self.compliance = wp.array(A["compliance"], dtype=float, device=d)
        self.lambdas = wp.zeros(len(T.edges), dtype=float, device=d)
        self.active = wp.ones(n, dtype=int, device=d)
        self.ids = [wp.array(g, dtype=int, device=d) for g in T.groups]
        self.counts = [wp.array([len(g)], dtype=int, device=d) for g in T.groups]
        self.use_unilateral = bool(A["unilateral"].any())
        self.unilateral = wp.array(A["unilateral"], dtype=int, device=d)
        self.use_hinges = len(T.hinges) > 0 and np.all(np.isfinite(A["hinge_compliance"]))
        if len(T.hinges) and not self.use_hinges:
            raise ValueError("dihedral scene with B = 0: build the scene with bend_model='none'")
        if self.use_hinges:
            self.hinges = wp.array(T.hinges, dtype=wp.vec4i, device=d)
            self.hrest = wp.zeros(len(T.hinges), dtype=float, device=d)
            self.hcomp = wp.array(A["hinge_compliance"], dtype=float, device=d)
            self.hlambdas = wp.zeros(len(T.hinges), dtype=float, device=d)
            self.hids = [wp.array(g, dtype=int, device=d) for g in T.hinge_groups]
        self.collider = scene.collider
        self.use_graph = use_graph and wp.get_device(d).is_cuda
        self.graphs = {}

        self._substep(kappa.h)
        self._zero_velocity()
        wp.synchronize()
        self.reset()

    def _zero_velocity(self):
        self.velocity.zero_()

    def _substep(self, h):
        d = self.device
        n = self.sc.n
        self.lambdas.zero_()
        if self.use_hinges:
            self.hlambdas.zero_()
        if self.drag_on:
            wp.launch(K.vertex_normals, n, [self.x, self.faces, self.vf_off, self.vf_faces, self.normals], device=d)
        wp.launch(K.predict_ext, n, [self.x, self.old, self.velocity, self.invmass, self.targets, self.gscale,
                                     self.gravity, h, self.damping, self.normals, self.drag_lin, self.drag_quad,
                                     self.drag_on], device=d)
        for _ in range(self.kappa.iterations):
            for ids, count, g in zip(self.ids, self.counts, self.sc.topo.groups):
                if self.use_unilateral:
                    wp.launch(K.solve_edges_unilateral, len(g), [self.x, self.invmass, self.edges, self.rest,
                                                                self.compliance, self.lambdas, ids, self.unilateral,
                                                                h], device=d)
                else:
                    wp.launch(K.solve_edges, len(g), [self.x, self.invmass, self.edges, self.rest, self.compliance,
                                                     self.lambdas, ids, count, self.active, 0, h], device=d)
            if self.use_hinges:
                for hids, g in zip(self.hids, self.sc.topo.hinge_groups):
                    wp.launch(K.solve_hinges, len(g), [self.x, self.invmass, self.hinges, self.hrest, self.hcomp,
                                                      self.hlambdas, hids, h], device=d)
            if self.collider is not None:
                c = self.collider
                wp.launch(K.cylinder_contact, n, [self.x, self.invmass, float(c["y"]), float(c["z"]),
                                                  float(c["radius"])], device=d)
        wp.launch(K.finish, n, [self.x, self.old, self.velocity, h], device=d)

    def _frame(self):
        for _ in range(self.kappa.substeps):
            self._substep(self.kappa.h)

    def _quasistatic(self, count):
        for _ in range(count):
            self._zero_velocity()
            self._substep(self.kappa.h)
        self._zero_velocity()

    def _graph(self, key, fn, *args):
        if not self.use_graph:
            fn(*args)
            return
        if key not in self.graphs:
            with wp.ScopedCapture(device=self.device) as cap:
                fn(*args)
            self.graphs[key] = cap.graph
        wp.capture_launch(self.graphs[key])

    def reset(self):
        self.x.assign(self.sc.v0)
        self.targets.assign(self.sc.v0)
        self.velocity.zero_()
        self.lambdas.zero_()
        wp.synchronize()

    def set_state(self, x, v=None):
        self.x.assign(np.asarray(x, np.float32))
        if v is None:
            self.velocity.zero_()
        else:
            self.velocity.assign(np.asarray(v, np.float32))

    def state(self):
        return self.x.numpy(), self.velocity.numpy()

    def step_frames(self, count=1):
        for _ in range(count):
            self._graph("frame", self._frame)

    def settle(self, substeps=2000, chunk=100, tol=0.0, max_chunks=None):
        done, hist = 0, []
        while done < substeps:
            x0 = self.x.numpy()
            self._graph(("qs", chunk), self._quasistatic, chunk)
            done += chunk
            dx = float(np.abs(self.x.numpy() - x0).max())
            hist.append(dx)
            if dx <= tol:
                break
        return hist

    def ringdown(self, nframes, sensor_ids, record_all_every=0):
        ids = wp.array(np.asarray(sensor_ids, np.int32), dtype=int, device=self.device)
        hist = wp.zeros((nframes + 1, len(sensor_ids)), dtype=wp.vec3, device=self.device)
        wp.launch(K.record_rows, len(sensor_ids), [self.x, ids, 0, hist], device=self.device)
        snaps = []
        for k in range(1, nframes + 1):
            self._graph("frame", self._frame)
            wp.launch(K.record_rows, len(sensor_ids), [self.x, ids, k, hist], device=self.device)
            if record_all_every and k % record_all_every == 0:
                snaps.append(self.x.numpy())
        wp.synchronize()
        return hist.numpy(), (np.asarray(snaps) if snaps else None)

    def time_frames(self, nframes=200, repeats=5, warm=20):
        self.step_frames(warm)
        wp.synchronize()
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            self.step_frames(nframes)
            wp.synchronize()
            times.append((time.perf_counter() - t0) * 1000 / nframes)
        return dict(min_ms=float(np.min(times)), median_ms=float(np.median(times)), all_ms=[float(t) for t in times],
                    nframes=nframes, repeats=repeats)
