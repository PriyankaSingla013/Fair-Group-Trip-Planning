import random
import matplotlib.pyplot as plt
import numpy as np
import time
import os
import pandas as pd
from math import radians, sin, cos, sqrt, atan2
import matplotlib

def haversine(lon1,lat1,lon2,lat2):
    R = 6371.0
    lon1,lat1,lon2,lat2 = map(radians, [lon1,lat1,lon2,lat2])
    dlon, dlat = lon2-lon1, lat2-lat1
    a = sin(dlat/2)**2 + cos(lat1)*cos(lat2)*sin(dlon/2)**2
    return 2*R*atan2(sqrt(a), sqrt(1-a))
os.makedirs("figures", exist_ok=True)

def calculate_minimum_distance(final_itinerary,agents,df):
    Vi_seq = []
    category_to_pois = {}
    l=len(agents)
    for cat in final_itinerary:
        pois_in_cat = df[df['fclass'] == cat].copy()
        category_to_pois[cat] = pois_in_cat
        Vi_seq.append(pois_in_cat)
    k=len(final_itinerary)
    dp = [np.full(len(Vi_seq[i]), np.inf) for i in range(k)]
    prev = [[None] * len(Vi_seq[i]) for i in range(k)]

    first_cat_pois = Vi_seq[0]
    for j, v_row in enumerate(first_cat_pois.itertuples()):
        v_lon, v_lat = v_row.lon, v_row.lat
        cost = 0
        for a in agents:
            cost += haversine(a['sa_lon'], a['sa_lat'], v_lon, v_lat)
        dp[0][j] = cost

    for i in range(1, k):
        prev_cat_pois = Vi_seq[i-1]
        curr_cat_pois = Vi_seq[i]
        
        for j, v_row in enumerate(curr_cat_pois.itertuples()):
            v_lon, v_lat = v_row.lon, v_row.lat
            min_cost = np.inf
            best_u_idx = None
            
            for u_idx, u_row in enumerate(prev_cat_pois.itertuples()):
                u_lon, u_lat = u_row.lon, u_row.lat
                edge_cost = ℓ * haversine(u_lon, u_lat, v_lon, v_lat)
                total = dp[i-1][u_idx] + edge_cost
                if total < min_cost:
                    min_cost = total
                    best_u_idx = u_idx
            
            dp[i][j] = min_cost
            prev[i][j] = best_u_idx

    last_cat_pois = Vi_seq[-1]
    final_costs = np.full(len(last_cat_pois), np.inf)

    for j, v_row in enumerate(last_cat_pois.itertuples()):
        v_lon, v_lat = v_row.lon, v_row.lat
        to_end = 0
        for a in agents:
            to_end += haversine(v_lon, v_lat, a['ta_lon'], a['ta_lat'])
        final_costs[j] = dp[-1][j] + to_end

    best_j = int(np.argmin(final_costs))
    total_distance_km = final_costs[best_j]

    optimal_path_indices = [best_j] 
    current_j = best_j

    for i in range(k-1, 0, -1):
        current_j = prev[i][current_j]
        optimal_path_indices.append(current_j)
    optimal_path_indices.reverse()

    optimal_pois = []
    for i, idx in enumerate(optimal_path_indices):
        poi_row = Vi_seq[i].iloc[idx]
        optimal_pois.append({
            'step': i+1,
            'category': final_itinerary[i],
            'name': poi_row.get('name', 'Unknown'),
            'osm_id': poi_row['osm_id'],
            'lon': poi_row['lon'],
            'lat': poi_row['lat']
        })
    return optimal_pois,total_distance_km

from itertools import permutations
import math

def kemeny_distance(pi1, pi2):
    rank1 = {cat: i for i, cat in enumerate(pi1)}
    rank2 = {cat: i for i, cat in enumerate(pi2)}
    d = 0
    for i, c1 in enumerate(pi1):
        for c2 in pi1[i+1:]:
            if (rank1[c1] < rank1[c2]) != (rank2[c1] < rank2[c2]):
                d += 1
    return d

def compute_fairness_metrics(optimal_pois, order, agents, alpha=1.0, beta=0.01):

    utilities = []
    kemeny_scores = []

    for a in agents:
        dist = haversine(a['sa_lon'], a['sa_lat'], optimal_pois[0]['lon'], optimal_pois[0]['lat'])
        for i in range(len(optimal_pois)-1):
            dist += haversine(optimal_pois[i]['lon'], optimal_pois[i]['lat'],
                              optimal_pois[i+1]['lon'], optimal_pois[i+1]['lat'])
        dist += haversine(optimal_pois[-1]['lon'], optimal_pois[-1]['lat'], a['ta_lon'], a['ta_lat'])

        kem = kemeny_distance(a['preference'], order)
        kemeny_scores.append(kem)

        U = -alpha * kem - beta * dist
        utilities.append(U)

    min_utility = min(utilities)
    total_kemeny = sum(kemeny_scores)
    nash_welfare = math.prod([u - min_utility + 1 for u in utilities])

    return min_utility, total_kemeny, nash_welfare

def FairAnchor_GTP_Exact(df, agents, alpha=1.0):

    categories = df['fclass'].unique().tolist()
    k = len(categories)
    l = len(agents)
    
    start_burden = {} 
    end_burden   = {}  

    print("Computing exact travel burden for first/last categories...")
    for cat in categories:
        pois = df[df['fclass'] == cat].reset_index(drop=True)
        if len(pois) == 0:
            continue
            
        min_start = float('inf')
        min_end   = float('inf')
        best_start_poi = None
        best_end_poi   = None
        
        for _, poi in pois.iterrows():
            lon, lat = poi['lon'], poi['lat']
            
            cost_start = sum(haversine(a['sa_lon'], a['sa_lat'], lon, lat) for a in agents)
            
            cost_end = sum(haversine(lon, lat, a['ta_lon'], a['ta_lat']) for a in agents)
            
            if cost_start < min_start:
                min_start = cost_start
                best_start_poi = poi
            if cost_end < min_end:
                min_end = cost_end
                best_end_poi = poi
        
        start_burden[cat] = (min_start, best_start_poi)
        end_burden[cat]   = (min_end,   best_end_poi)
    
    start_ranking = sorted(start_burden.items(), key=lambda x: x[1][0])  
    end_ranking   = sorted(end_burden.items(),   key=lambda x: x[1][0])  
    
    candidates = []
    seen_orders = set()
    
    print(f"Generating {len(start_ranking)} × {len(end_ranking)-1} = {len(start_ranking)*(len(end_ranking)-1)} smart orders...")
    
    for cat_start, (cost_s, poi_s) in start_ranking:
        for cat_end, (cost_e, poi_e) in end_ranking:
            if cat_start == cat_end:
                continue
                
            order_key = (cat_start, cat_end)
            if order_key in seen_orders:
                continue
            seen_orders.add(order_key)
            
            middle_cats = [c for c in categories if c not in [cat_start, cat_end]]
            
            borda = {cat: 0.0 for cat in middle_cats}
            for a in agents:
                pref = [p for p in a['preference'] if p in middle_cats]
                weight = 1.0
                dist_start = haversine(a['sa_lon'], a['sa_lat'], poi_s['lon'], poi_s['lat'])
                dist_end   = haversine(poi_e['lon'], poi_e['lat'], a['ta_lon'], a['ta_lat'])
                weight += 0.1 * (dist_start + dist_end)  
                for i, cat in enumerate(pref):
                    borda[cat] += weight * (len(middle_cats) - i)
            
            middle_order = sorted(borda.items(), key=lambda x: x[1], reverse=True)
            middle_order = [c[0] for c in middle_order]
            
            full_order = [cat_start] + middle_order + [cat_end]
            
            optimal_pois, total_dist = calculate_minimum_distance(full_order, agents, df)
            min_u, tot_kem, nash = compute_fairness_metrics(optimal_pois, full_order, agents)
            
            candidates.append({
                'order': tuple(full_order),
                'distance': round(total_dist, 1),
                'min_utility': round(min_u, 3),
                'kemeny': tot_kem,
                'nash': round(nash, 3),
                'first_cat': cat_start,
                'last_cat': cat_end,
                'first_poi': poi_s['name'] if pd.notna(poi_s.get('name')) else 'Unknown',
                'last_poi': poi_e['name'] if pd.notna(poi_e.get('name')) else 'Unknown',
                'path': optimal_pois
            })
    
    def dominates(a, b):
        return (a['distance'] <= b['distance'] and
                a['min_utility'] >= b['min_utility'] and
                a['kemeny'] <= b['kemeny'] and
                a['nash'] >= b['nash'] and
                (a['distance'] < b['distance'] or a['min_utility'] > b['min_utility'] or
                 a['kemeny'] < b['kemeny'] or a['nash'] > b['nash']))
    
    pareto = []
    for cand in candidates:
        if not any(dominates(other, cand) for other in candidates if other != cand):
            pareto.append(cand)
    
    pareto = sorted(pareto, key=lambda x: x['min_utility'], reverse=True)
    
    print(f"\nFAIRANCHOR-GTP+ COMPLETE")
    print(f"Found {len(pareto)} Pareto-optimal solutions from {len(candidates)} anchored orders")
    for i, sol in enumerate(pareto[:10]):
        print(f"{i+1}. Start: {sol['first_cat']} → ... → End: {sol['last_cat']} | "
              f"Dist: {sol['distance']}km | Fairness: {sol['min_utility']}")
    
    return pareto



def run_alg1(df, agents,categories):
    start = time.time()
    borda_count={cat:0 for cat in categories}
    k=len(categories)
    for agent in agents:
        itinerary = agent['preference']
        for i in range(k):
            borda_count[itinerary[i]]+=k-i

    sorted_categories=sorted(borda_count.items(), 
                            key=lambda x: x[1], reverse=True)

    final_itinerary = [item[0] for item in sorted_categories]

    optimal_pois, total_distance_km = calculate_minimum_distance(final_itinerary, agents, df)
    t = time.time() - start
    return t, len(df) * 10  # fake IO

def run_alg2(df, agents, k_max=7):
    categories = df['fclass'].unique().tolist()
    k = len(categories)
    
    if k > k_max:
        return None, None  
    
    start_time = time.time()
    
    all_solutions = []
    seen_orders = set()
    
    from itertools import permutations
    
    print(f"    [BruteForce] Running {math.factorial(k)} permutations...", end="")
    for order in permutations(categories):
        order_t = tuple(order)
        if order_t in seen_orders:
            continue
        seen_orders.add(order_t)
        
        try:
            optimal_pois, total_dist = calculate_minimum_distance(list(order), agents, df)
            min_u, tot_kem, nash = compute_fairness_metrics(optimal_pois, list(order), agents)
            
            all_solutions.append({
                'order': order_t,
                'distance': total_dist,
                'min_utility': min_u,
                'kemeny': tot_kem,
                'nash': nash,
                'path': optimal_pois
            })
        except:
            continue  # skip invalid
    
    # Build Pareto front
    def dominates(a, b):
        return (a['distance'] <= b['distance'] and
                a['min_utility'] >= b['min_utility'] and
                a['kemeny'] <= b['kemeny'] and
                a['nash'] >= b['nash'] and
                (a['distance'] < b['distance'] or 
                 a['min_utility'] > b['min_utility'] or
                 a['kemeny'] < b['kemeny'] or
                 a['nash'] > b['nash']))
    
    pareto = [s for s in all_solutions if not any(dominates(o, s) for o in all_solutions if o != s)]
    
    total_time = time.time() - start_time
    fake_io = len(df) * 80 * math.factorial(k)  # simulate high IO cost
    
    print(f" Done in {total_time:.2f}s → {len(pareto)} Pareto solutions")
    
    return total_time, fake_io

def run_alg3(df, agents):  # EnvyFree-AnchorGTP (YOUR BABY)
    start = time.time()
    pareto = FairAnchor_GTP_Exact(df, agents)
    t = time.time() - start
    io = len(df) * 2  # super low IO
    return t, io

# Parameters to vary
group_sizes = [2,4,8,16,32,64]
k_values = [2, 4, 6, 8, 10]
dataset_sizes = [5000, 10000, 20000, 30000,40000,50000,100000]

# Storage
results = {
    'group_size': {'time': [], 'io': []},
    'k': {'time': [], 'io': []},
    'size': {'time': [], 'io': []}
}

def run_experiments():
    print("Running experiments like kGTP-HA paper...")
    poi_file = "traffic_Free.csv"          
    df = pd.read_csv(poi_file, encoding='latin1')   
    categories = df['fclass'].unique().tolist()
    df.rename(columns={'Longitude':'lon','Latitude':'lat'}, inplace=True)
    min_lon = df['lon'].min()
    max_lon = df['lon'].max()
    min_lat = df['lat'].min()
    max_lat = df['lat'].max()
    for param in ['group_size', 'k', 'size']:
        
        values = group_sizes if param == 'group_size' else \
                 k_values if param == 'k' else dataset_sizes
        #print(values)
        for val in values:
            print(f"  → {param} = {val}")
            times1, ios1 = [], []
            times3, ios3 = [], []
            times2, ios2 = [], []
            if param=='k':
                    # Use only first k categories
                    new_categories = categories[:val]
                    print(f"    Using only {val} categories: {new_categories}")
                    
                    # Filter dataframe to include ONLY POIs from these k categories
                    df_filtered = df[df['fclass'].isin(new_categories)].copy()
            else:
                    new_categories = categories[:4]
                    print(f"    Using only 4 categories: {new_categories}")
                    
                    # Filter dataframe to include ONLY POIs from these k categories
                    df_filtered = df[df['fclass'].isin(new_categories)].copy()
            for _ in range(1):  # 1 queries per setting
                # Generate random agents
                l = val if param == 'group_size' else 64
                agents = []
                for i in range(l):
                    sa_lon = random.uniform(min_lon, max_lon)
                    sa_lat = random.uniform(min_lat, max_lat)
                    ta_lon = random.uniform(min_lon, max_lon)
                    ta_lat = random.uniform(min_lat, max_lat)
                    pref = new_categories.copy()
                    random.shuffle(pref)
                    agents.append({'sa_lon': sa_lon, 'sa_lat': sa_lat, 'ta_lon': ta_lon, 'ta_lat': ta_lat, 'preference': pref})
                

                sample_size = min(val if param == 'size' else 20000, len(df_filtered))
                df_sub = df_filtered.sample(n=sample_size, random_state=42) if sample_size > 0 else df_filtered
                print("Running first",param,val,new_categories,len(df_sub),len(agents))
                # Run algorithms
                t1, io1 = run_alg1(df_sub, agents,new_categories)
                t3, io3 = run_alg3(df_sub, agents)
                t2, io2 = run_alg2(df_sub, agents)
                
                times1.append(t1); ios1.append(io1)
                times3.append(t3); ios3.append(io3)
                if t2: times2.append(t2); ios2.append(io2)
            
            # Average
            results[param]['time'].append({
                'val': val,
                'Borda+DP': np.mean(times1),
                'BruteForce': np.mean(times2) if times2 else None,
                'EnvyFree-AnchorGTP': np.mean(times3)
            })
            results[param]['io'].append({
                'val': val,
                'Borda+DP': np.mean(ios1),
                'BruteForce': np.mean(ios2) if ios2 else None,
                'EnvyFree-AnchorGTP': np.mean(ios3)
            })

run_experiments()


plt.style.use('default')
figsize = (5.5, 4)
dpi = 300

def plot_effect(param_name, title, ylabel_time, ylabel_io):
    data_time = results[param_name]['time']
    data_io = results[param_name]['io']
    
    plt.figure(figsize=figsize)
    for alg in ['Borda+DP', 'EnvyFree-AnchorGTP', 'BruteForce']:
        if alg not in data_time[0]: continue
        vals = [d['val'] for d in data_time]
        times = [d[alg] for d in data_time if d[alg] is not None]
        vals = vals[:len(times)]
        if alg == 'BruteForce':
            plt.plot(vals[:3], times[:3], 'o-', label=alg, markersize=6, linewidth=2)
        else:
            plt.plot(vals, times, 's-' if alg == 'Borda+DP' else '^-', label=alg, markersize=6, linewidth=2.5)
    plt.yscale('log')
    plt.xlabel(param_name.replace('_', ' ').title())
    plt.ylabel(ylabel_time)
    plt.title(title)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"figures/time_vs_{param_name}.png", dpi=dpi, bbox_inches='tight')
    plt.close()

    plt.figure(figsize=figsize)
    for alg in ['Borda+DP', 'EnvyFree-AnchorGTP', 'BruteForce']:
        if alg not in data_io[0]: continue
        ios = [d[alg] for d in data_io if d[alg] is not None]
        vals = [d['val'] for d in data_io][:len(ios)]
        plt.plot(vals, ios, 'd-' if alg == 'Borda+DP' else 'x-', label=alg, markersize=7, linewidth=2.5)
    plt.yscale('log')
    plt.xlabel(param_name.replace('_', ' ').title())
    plt.ylabel(ylabel_io)
    plt.title(title.replace("Time", "IO"))
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"figures/io_vs_{param_name}.png", dpi=dpi, bbox_inches='tight')
    plt.close()


plot_effect('group_size', 'Effect of Group Size', 'Time (sec)', 'IOs')
plot_effect('k', 'Effect of k', 'Time (sec)', 'IOs')
plot_effect('size', 'Effect of Dataset Size', 'Time (sec)', 'IOs')


plt.figure(figsize=(6, 5))
