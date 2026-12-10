# Float64 Warp kernels for XPBD linearisation
import warp as wp

F0 = wp.constant(wp.float64(0.0))
F1 = wp.constant(wp.float64(1.0))
F2 = wp.constant(wp.float64(2.0))
EPS_L = wp.constant(wp.float64(1e-8))
EPS_E = wp.constant(wp.float64(1e-9))
EPS_S = wp.constant(wp.float64(1e-20))

@wp.kernel
def edges_base(x: wp.array(dtype=wp.vec3d), invm: wp.array(dtype=wp.float64), edges: wp.array(dtype=wp.vec2i),
               rest: wp.array(dtype=wp.float64), comp: wp.array(dtype=wp.float64), uni: wp.array(dtype=int),
               lam: wp.array(dtype=wp.float64), ids: wp.array(dtype=int), h: wp.float64):
    t = wp.tid()
    e = ids[t]
    i = edges[e][0]
    j = edges[e][1]
    wi = invm[i]
    wj = invm[j]
    d = x[i] - x[j]
    L = wp.sqrt(wp.dot(d, d))
    if wi + wj > F0 and L > EPS_L:
        alpha = comp[e] / (h * h)
        dl = (-(L - rest[e]) - alpha * lam[e]) / (wi + wj + alpha)
        if uni[e] == 1 and lam[e] + dl > F0:
            dl = -lam[e]
        lam[e] = lam[e] + dl
        n = d / L
        x[i] = x[i] + n * (wi * dl)
        x[j] = x[j] - n * (wj * dl)

@wp.kernel
def edges_tan(x: wp.array(dtype=wp.vec3d), invm: wp.array(dtype=wp.float64), edges: wp.array(dtype=wp.vec2i),
              rest: wp.array(dtype=wp.float64), comp: wp.array(dtype=wp.float64), uni: wp.array(dtype=int),
              lam: wp.array(dtype=wp.float64), ids: wp.array(dtype=int), h: wp.float64,
              dx: wp.array2d(dtype=wp.vec3d), dlam: wp.array2d(dtype=wp.float64)):
    b, t = wp.tid()
    e = ids[t]
    i = edges[e][0]
    j = edges[e][1]
    wi = invm[i]
    wj = invm[j]
    d = x[i] - x[j]
    L = wp.sqrt(wp.dot(d, d))
    if wi + wj > F0 and L > EPS_L:
        alpha = comp[e] / (h * h)
        den = wi + wj + alpha
        dl = (-(L - rest[e]) - alpha * lam[e]) / den
        n = d / L
        dd = dx[b, i] - dx[b, j]
        dL = wp.dot(n, dd)
        ddl = (-dL - alpha * dlam[b, e]) / den
        if uni[e] == 1 and lam[e] + dl > F0:
            dl = -lam[e]
            ddl = -dlam[b, e]
        dn = (dd - n * dL) / L
        g = n * ddl + dn * dl
        dlam[b, e] = dlam[b, e] + ddl
        dx[b, i] = dx[b, i] + g * wi
        dx[b, j] = dx[b, j] - g * wj

@wp.func
def hinge_terms(x1: wp.vec3d, x2: wp.vec3d, x3: wp.vec3d, x4: wp.vec3d):
    E = x4 - x3
    el = wp.sqrt(wp.dot(E, E))
    N1 = wp.cross(x1 - x3, x1 - x4)
    N2 = wp.cross(x2 - x4, x2 - x3)
    s1 = wp.dot(N1, N1)
    s2 = wp.dot(N2, N2)
    return E, el, N1, N2, s1, s2

@wp.kernel
def hinges_base(x: wp.array(dtype=wp.vec3d), invm: wp.array(dtype=wp.float64), hinges: wp.array(dtype=wp.vec4i),
                comp: wp.array(dtype=wp.float64), lam: wp.array(dtype=wp.float64), ids: wp.array(dtype=int),
                h: wp.float64):
    t = wp.tid()
    hh = ids[t]
    q = hinges[hh]
    x1 = x[q[0]]
    x2 = x[q[1]]
    x3 = x[q[2]]
    x4 = x[q[3]]
    E, el, N1, N2, s1, s2 = hinge_terms(x1, x2, x3, x4)
    if el > EPS_E and s1 > EPS_S and s2 > EPS_S:
        n1 = N1 / wp.sqrt(s1)
        n2 = N2 / wp.sqrt(s2)
        eh = E / el
        theta = wp.atan2(wp.dot(wp.cross(n2, n1), eh), wp.dot(n1, n2))
        u1 = N1 * (el / s1)
        u2 = N2 * (el / s2)
        u3 = N1 * (wp.dot(x1 - x4, E) / (el * s1)) + N2 * (wp.dot(x2 - x4, E) / (el * s2))
        u4 = N1 * (-wp.dot(x1 - x3, E) / (el * s1)) + N2 * (-wp.dot(x2 - x3, E) / (el * s2))
        w1 = invm[q[0]]
        w2 = invm[q[1]]
        w3 = invm[q[2]]
        w4 = invm[q[3]]
        alpha = comp[hh] / (h * h)
        den = w1 * wp.dot(u1, u1) + w2 * wp.dot(u2, u2) + w3 * wp.dot(u3, u3) + w4 * wp.dot(u4, u4) + alpha
        if den > F0:
            dl = (-theta - alpha * lam[hh]) / den
            lam[hh] = lam[hh] + dl
            x[q[0]] = x1 + u1 * (w1 * dl)
            x[q[1]] = x2 + u2 * (w2 * dl)
            x[q[2]] = x3 + u3 * (w3 * dl)
            x[q[3]] = x4 + u4 * (w4 * dl)

@wp.kernel
def hinges_tan(x: wp.array(dtype=wp.vec3d), invm: wp.array(dtype=wp.float64), hinges: wp.array(dtype=wp.vec4i),
               comp: wp.array(dtype=wp.float64), lam: wp.array(dtype=wp.float64), ids: wp.array(dtype=int),
               h: wp.float64, dx: wp.array2d(dtype=wp.vec3d), dlam: wp.array2d(dtype=wp.float64)):
    b, t = wp.tid()
    hh = ids[t]
    q = hinges[hh]
    x1 = x[q[0]]
    x2 = x[q[1]]
    x3 = x[q[2]]
    x4 = x[q[3]]
    E, el, N1, N2, s1, s2 = hinge_terms(x1, x2, x3, x4)
    if el > EPS_E and s1 > EPS_S and s2 > EPS_S:
        d1 = dx[b, q[0]]
        d2 = dx[b, q[1]]
        d3 = dx[b, q[2]]
        d4 = dx[b, q[3]]

        dE = d4 - d3
        de = wp.dot(E, dE) / el
        A1 = x1 - x3
        B1 = x1 - x4
        A2 = x2 - x4
        B2 = x2 - x3
        dA1 = d1 - d3
        dB1 = d1 - d4
        dA2 = d2 - d4
        dB2 = d2 - d3
        dN1 = wp.cross(dA1, B1) + wp.cross(A1, dB1)
        dN2 = wp.cross(dA2, B2) + wp.cross(A2, dB2)
        ds1 = F2 * wp.dot(N1, dN1)
        ds2 = F2 * wp.dot(N2, dN2)
        r1 = wp.sqrt(s1)
        r2 = wp.sqrt(s2)
        n1 = N1 / r1
        n2 = N2 / r2
        dn1 = (dN1 - n1 * (ds1 / (F2 * r1))) / r1
        dn2 = (dN2 - n2 * (ds2 / (F2 * r2))) / r2
        eh = E / el
        deh = (dE - eh * de) / el
        c21 = wp.cross(n2, n1)
        Y = wp.dot(c21, eh)
        X = wp.dot(n1, n2)
        dY = wp.dot(wp.cross(dn2, n1) + wp.cross(n2, dn1), eh) + wp.dot(c21, deh)
        dX = wp.dot(dn1, n2) + wp.dot(n1, dn2)
        theta = wp.atan2(Y, X)
        dtheta = (X * dY - Y * dX) / (X * X + Y * Y)

        k1 = el / s1
        k2 = el / s2
        dk1 = de / s1 - el * ds1 / (s1 * s1)
        dk2 = de / s2 - el * ds2 / (s2 * s2)
        u1 = N1 * k1
        u2 = N2 * k2
        du1 = dN1 * k1 + N1 * dk1
        du2 = dN2 * k2 + N2 * dk2
        es1 = el * s1
        es2 = el * s2
        des1 = de * s1 + el * ds1
        des2 = de * s2 + el * ds2
        p3 = wp.dot(B1, E)
        q3 = wp.dot(A2, E)
        p4 = -wp.dot(A1, E)
        q4 = -wp.dot(B2, E)
        dp3 = wp.dot(dB1, E) + wp.dot(B1, dE)
        dq3 = wp.dot(dA2, E) + wp.dot(A2, dE)
        dp4 = -(wp.dot(dA1, E) + wp.dot(A1, dE))
        dq4 = -(wp.dot(dB2, E) + wp.dot(B2, dE))
        a3 = p3 / es1
        b3 = q3 / es2
        a4 = p4 / es1
        b4 = q4 / es2
        da3 = dp3 / es1 - p3 * des1 / (es1 * es1)
        db3 = dq3 / es2 - q3 * des2 / (es2 * es2)
        da4 = dp4 / es1 - p4 * des1 / (es1 * es1)
        db4 = dq4 / es2 - q4 * des2 / (es2 * es2)
        u3 = N1 * a3 + N2 * b3
        u4 = N1 * a4 + N2 * b4
        du3 = dN1 * a3 + N1 * da3 + dN2 * b3 + N2 * db3
        du4 = dN1 * a4 + N1 * da4 + dN2 * b4 + N2 * db4
        w1 = invm[q[0]]
        w2 = invm[q[1]]
        w3 = invm[q[2]]
        w4 = invm[q[3]]
        alpha = comp[hh] / (h * h)
        den = w1 * wp.dot(u1, u1) + w2 * wp.dot(u2, u2) + w3 * wp.dot(u3, u3) + w4 * wp.dot(u4, u4) + alpha
        dden = F2 * (w1 * wp.dot(u1, du1) + w2 * wp.dot(u2, du2) + w3 * wp.dot(u3, du3) + w4 * wp.dot(u4, du4))
        if den > F0:
            dl = (-theta - alpha * lam[hh]) / den
            ddl = (-dtheta - alpha * dlam[b, hh]) / den - dl * dden / den
            dlam[b, hh] = dlam[b, hh] + ddl
            dx[b, q[0]] = d1 + (u1 * ddl + du1 * dl) * w1
            dx[b, q[1]] = d2 + (u2 * ddl + du2 * dl) * w2
            dx[b, q[2]] = d3 + (u3 * ddl + du3 * dl) * w3
            dx[b, q[3]] = d4 + (u4 * ddl + du4 * dl) * w4

@wp.kernel
def cylinder_base(x: wp.array(dtype=wp.vec3d), pinned: wp.array(dtype=int), cy: wp.float64, cz: wp.float64,
                  radius: wp.float64):
    i = wp.tid()
    if pinned[i] == 1:
        return
    p = x[i]
    dy = p[1] - cy
    dz = p[2] - cz
    r = wp.sqrt(dy * dy + dz * dz)
    if r < radius and r > EPS_E:
        s = radius / r
        x[i] = wp.vec3d(p[0], cy + dy * s, cz + dz * s)

@wp.kernel
def cylinder_tan(x: wp.array(dtype=wp.vec3d), pinned: wp.array(dtype=int), cy: wp.float64, cz: wp.float64,
                 radius: wp.float64, dx: wp.array2d(dtype=wp.vec3d)):
    b, i = wp.tid()
    if pinned[i] == 1:
        return
    p = x[i]
    dy = p[1] - cy
    dz = p[2] - cz
    r = wp.sqrt(dy * dy + dz * dz)
    if r < radius and r > EPS_E:
        s = radius / r
        d = dx[b, i]
        dr = (dy * d[1] + dz * d[2]) / r
        dsc = -radius * dr / (r * r)
        dx[b, i] = wp.vec3d(d[0], d[1] * s + dy * dsc, d[2] * s + dz * dsc)

@wp.kernel
def seed_unit(dx: wp.array2d(dtype=wp.vec3d), vid: wp.array(dtype=int), comp: wp.array(dtype=int)):
    b = wp.tid()
    v = wp.vec3d(F0, F0, F0)
    v[comp[b]] = F1
    dx[b, vid[b]] = v

@wp.kernel
def gather_dofs(dx: wp.array2d(dtype=wp.vec3d), vid: wp.array(dtype=int), comp: wp.array(dtype=int),
                out: wp.array2d(dtype=wp.float64)):
    b, r = wp.tid()
    out[b, r] = dx[b, vid[r]][comp[r]]
