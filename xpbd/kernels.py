# Float32 Warp kernels for XPBD cloth simulation
import warp as wp

@wp.kernel
def predict_ext(x: wp.array(dtype=wp.vec3), old: wp.array(dtype=wp.vec3),
                velocity: wp.array(dtype=wp.vec3), invmass: wp.array(dtype=float),
                targets: wp.array(dtype=wp.vec3), gscale: wp.array(dtype=float), gravity: wp.vec3,
                dt: float, damping: float, normals: wp.array(dtype=wp.vec3),
                drag_lin: wp.array(dtype=float), drag_quad: wp.array(dtype=float), drag_on: int):
    i = wp.tid()
    old[i] = x[i]
    if invmass[i] == 0.0:
        x[i] = targets[i]
    else:

        velocity[i] = velocity[i] * wp.exp(-damping * dt) + gravity * gscale[i] * dt
        if drag_on == 1:

            v = velocity[i]
            n = normals[i]
            vn = wp.dot(v, n)
            vn1 = vn * wp.exp(-drag_lin[i] * dt)
            vn2 = vn1 / (1.0 + drag_quad[i] * wp.abs(vn1) * dt)
            velocity[i] = v + (vn2 - vn) * n
        x[i] = x[i] + velocity[i] * dt

@wp.kernel
def solve_edges(x: wp.array(dtype=wp.vec3), inverse_mass: wp.array(dtype=float),
                edges: wp.array(dtype=wp.vec2i), rest: wp.array(dtype=float),
                compliance: wp.array(dtype=float), lambdas: wp.array(dtype=float),
                ids: wp.array(dtype=int), count: wp.array(dtype=int),
                active: wp.array(dtype=int), local: int, dt: float):
    tid = wp.tid()
    if tid >= count[0]:
        return
    e = ids[tid]
    pair = edges[e]
    i, j = pair[0], pair[1]
    wi = float(inverse_mass[i])
    wj = float(inverse_mass[j])
    if local == 1:
        wi = wi * float(active[i])
        wj = wj * float(active[j])
    delta = x[i] - x[j]
    length = wp.length(delta)
    alpha = compliance[e] / (dt * dt)
    if wi + wj > 0.0 and length > 1e-8:
        dl = (-(length - rest[e]) - alpha * lambdas[e]) / (wi + wj + alpha)
        lambdas[e] = lambdas[e] + dl
        n = delta / length
        x[i] = x[i] + wi * dl * n
        x[j] = x[j] - wj * dl * n

@wp.kernel
def solve_edges_unilateral(x: wp.array(dtype=wp.vec3), inverse_mass: wp.array(dtype=float),
                           edges: wp.array(dtype=wp.vec2i), rest: wp.array(dtype=float),
                           compliance: wp.array(dtype=float), lambdas: wp.array(dtype=float),
                           ids: wp.array(dtype=int), unilateral: wp.array(dtype=int), dt: float):
    tid = wp.tid()
    e = ids[tid]
    pair = edges[e]
    i, j = pair[0], pair[1]
    wi = float(inverse_mass[i])
    wj = float(inverse_mass[j])
    delta = x[i] - x[j]
    length = wp.length(delta)
    alpha = compliance[e] / (dt * dt)
    if wi + wj > 0.0 and length > 1e-8:
        dl = (-(length - rest[e]) - alpha * lambdas[e]) / (wi + wj + alpha)
        if unilateral[e] == 1 and lambdas[e] + dl > 0.0:
            dl = -lambdas[e]
        lambdas[e] = lambdas[e] + dl
        n = delta / length
        x[i] = x[i] + wi * dl * n
        x[j] = x[j] - wj * dl * n

@wp.kernel
def finish(x: wp.array(dtype=wp.vec3), old: wp.array(dtype=wp.vec3),
           velocity: wp.array(dtype=wp.vec3), dt: float):
    i = wp.tid()
    velocity[i] = (x[i] - old[i]) / dt

@wp.kernel
def vertex_normals(x: wp.array(dtype=wp.vec3), faces: wp.array(dtype=wp.vec3i),
                   offsets: wp.array(dtype=int), faces_of: wp.array(dtype=int),
                   normals: wp.array(dtype=wp.vec3)):
    i = wp.tid()
    acc = wp.vec3(0.0, 0.0, 0.0)
    for k in range(offsets[i], offsets[i + 1]):
        f = faces[faces_of[k]]
        a = x[f[0]]
        acc = acc + wp.cross(x[f[1]] - a, x[f[2]] - a)
    ln = wp.length(acc)
    if ln > 0.0:
        acc = acc / ln
    normals[i] = acc

@wp.kernel
def solve_hinges(x: wp.array(dtype=wp.vec3), inverse_mass: wp.array(dtype=float),
                 hinges: wp.array(dtype=wp.vec4i), rest_angle: wp.array(dtype=float),
                 compliance: wp.array(dtype=float), lambdas: wp.array(dtype=float),
                 ids: wp.array(dtype=int), dt: float):
    tid = wp.tid()
    h = ids[tid]
    q = hinges[h]
    i1 = q[0]
    i2 = q[1]
    i3 = q[2]
    i4 = q[3]
    x1 = x[i1]
    x2 = x[i2]
    x3 = x[i3]
    x4 = x[i4]
    E = x4 - x3
    el = wp.length(E)
    N1 = wp.cross(x1 - x3, x1 - x4)
    N2 = wp.cross(x2 - x4, x2 - x3)
    s1 = wp.dot(N1, N1)
    s2 = wp.dot(N2, N2)
    if el > 1e-9 and s1 > 1e-20 and s2 > 1e-20:
        n1 = N1 / wp.sqrt(s1)
        n2 = N2 / wp.sqrt(s2)
        eh = E / el
        theta = wp.atan2(wp.dot(wp.cross(n2, n1), eh), wp.dot(n1, n2))
        u1 = N1 * (el / s1)
        u2 = N2 * (el / s2)
        u3 = N1 * (wp.dot(x1 - x4, E) / (el * s1)) + N2 * (wp.dot(x2 - x4, E) / (el * s2))
        u4 = N1 * (-wp.dot(x1 - x3, E) / (el * s1)) + N2 * (-wp.dot(x2 - x3, E) / (el * s2))
        w1 = inverse_mass[i1]
        w2 = inverse_mass[i2]
        w3 = inverse_mass[i3]
        w4 = inverse_mass[i4]
        alpha = compliance[h] / (dt * dt)
        den = w1 * wp.dot(u1, u1) + w2 * wp.dot(u2, u2) + w3 * wp.dot(u3, u3) + w4 * wp.dot(u4, u4) + alpha
        if den > 0.0:
            dl = (-(theta - rest_angle[h]) - alpha * lambdas[h]) / den
            lambdas[h] = lambdas[h] + dl
            x[i1] = x1 + w1 * dl * u1
            x[i2] = x2 + w2 * dl * u2
            x[i3] = x3 + w3 * dl * u3
            x[i4] = x4 + w4 * dl * u4

@wp.kernel
def cylinder_contact(x: wp.array(dtype=wp.vec3), inverse_mass: wp.array(dtype=float),
                     cy: float, cz: float, radius: float):
    i = wp.tid()
    if inverse_mass[i] == 0.0:
        return
    p = x[i]
    dy = p[1] - cy
    dz = p[2] - cz
    r = wp.sqrt(dy * dy + dz * dz)
    if r < radius and r > 1e-9:
        s = radius / r
        x[i] = wp.vec3(p[0], cy + dy * s, cz + dz * s)

@wp.kernel
def record_rows(x: wp.array(dtype=wp.vec3), ids: wp.array(dtype=int), frame: int,
                history: wp.array2d(dtype=wp.vec3)):
    k = wp.tid()
    history[frame, k] = x[ids[k]]
