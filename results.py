from __future__ import print_function

import csv
import math
import os
import sys
from collections import OrderedDict


def finite(x):
    return not (math.isnan(x) or math.isinf(x))


def compare(reference, candidate):
    with open(reference, 'r') as ref, open(candidate, 'r') as other:
        a, b = csv.DictReader(ref), csv.DictReader(other)
        points, total, norm, maximum = 0, 0.0, 0.0, 0.0
        for left in a:
            right = next(b, None)
            if (right is None or left['inside'] != right['inside'] or
                max(abs(float(left[k]) - float(right[k])) for k in ('x', 'y')) > 1e-13):
                raise ValueError('Different grids: ' + candidate)
            u, v = float(left['u']), float(right['u'])
            if not (finite(u) and finite(v)):
                raise ValueError('Non-finite solution: ' + candidate)
            diff = abs(u-v)
            if left['inside'] == '1':
                points += 1
                total += diff*diff
                norm += u*u
            maximum = max(maximum, diff)
        if points == 0 or next(b, None) is not None:
            raise ValueError('Invalid number of nodes: ' + candidate)
        relative = math.sqrt(total/max(norm, 1e-300))
        csv.writer(sys.stdout, lineterminator='\n').writerow(
            [os.path.basename(reference), os.path.basename(candidate), points,
             '%.9g' % maximum, '%.9g' % math.sqrt(total/points), '%.9g' % relative])
        if maximum > 1e-7 or relative > 1e-7:
            raise ValueError('Solution differs from sequential reference: ' + candidate)


def median(values):
    ordered = sorted(values)
    mid = len(ordered)//2
    return ordered[mid] if len(ordered)%2 else (ordered[mid-1]+ordered[mid])/2.0


def summary(paths):
    groups = OrderedDict()
    keys = ['mode','M','N','processes','threads','px','py']
    measurements = ['seconds', 'total_seconds']
    for path in paths:
        with open(path, 'r') as stream:
            for row in csv.DictReader(stream):
                if row['status'] != 'ok':
                    raise ValueError('Failed run in ' + path)
                workload = ('fixed_' + row['iterations'] if
                            os.path.basename(os.path.dirname(path)).startswith(
                                ('cpu_', 'gpu1_', 'gpu2_', 'capacity_')) else 'converged')
                key = tuple(row[name] for name in keys) + (row['delta'], workload)
                groups.setdefault(key, []).append(row)
    if not groups:
        raise ValueError('No completed runs')
    baselines = {key[1:3]+key[-2:]: rows for key, rows in groups.items() if key[0]=='seq'}
    fields = [name for name in measurements if name in next(iter(groups.values()))[0]]
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(keys+['delta','workload','repeats','iterations_min','iterations_max']+
                    [label for name in fields for label in
                     ('median_'+name,'speedup_'+name,'efficiency_'+name)])
    for key, rows in groups.items():
        mode, m, n, p, t = key[:5]
        iterations = [int(row['iterations']) for row in rows]
        data = list(key)+[len(rows),min(iterations),max(iterations)]
        baseline = baselines.get((m,n)+key[-2:])
        for field in fields:
            seconds = median([float(row[field]) for row in rows])
            speedup, efficiency = '', ''
            if baseline and seconds > 0:
                speedup = median([float(row[field]) for row in baseline])/seconds
                efficiency = speedup/(int(p)*int(t))
            data += [seconds,speedup,efficiency]
        writer.writerow(data)


def metrics(paths):
    rows = []
    for path in paths:
        with open(path, 'r') as stream:
            rows.extend(csv.DictReader(stream))
    seq = {(r['M'],r['N'],r['delta'],r['iterations']): r for r in rows if r['mode']=='seq'}
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['mode','M','N','processes','threads','iterations','functional_rel_diff',
                     'norm_rel_diff','residual_abs_diff','status'])
    for row in rows:
        if row['mode']=='seq':
            continue
        reference = seq.get((row['M'],row['N'],row['delta'],row['iterations']))
        if not reference:
            continue
        diffs = []
        for name in ('functional','solution_norm','relative_residual'):
            a, b = float(reference[name]), float(row[name])
            diffs.append(abs(a-b) if name=='relative_residual' else abs(a-b)/max(abs(a),1e-300))
        ok = all(finite(d) and d < 1e-7 for d in diffs)
        writer.writerow([row[k] for k in ('mode','M','N','processes','threads','iterations')]+
                        diffs+['ok' if ok else 'check'])


if __name__ == '__main__':
    mode = sys.argv[1]
    if mode == 'compare':
        compare(*sys.argv[2:])
    elif mode == 'summary':
        summary(sys.argv[2:])
    elif mode == 'metrics':
        metrics(sys.argv[2:])
    else:
        sys.exit('Use compare, summary or metrics')
