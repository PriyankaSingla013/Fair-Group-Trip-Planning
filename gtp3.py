import pandas as pd
import random
import numpy as np

poi_file = "pofw_Free.csv"          
df = pd.read_csv(poi_file, encoding='latin1')   

df.rename(columns={'Longitude':'lon','Latitude':'lat'}, inplace=True)
categories = df['fclass'].unique().tolist()
k = len(categories)

min_lon = df['lon'].min()
max_lon = df['lon'].max()
min_lat = df['lat'].min()
max_lat = df['lat'].max()

l = 10
random.seed(42)     

agents = []

for i in range(l):
    sa_lon = random.uniform(min_lon, max_lon)
    sa_lat = random.uniform(min_lat, max_lat)
    
    ta_lon = random.uniform(min_lon, max_lon)
    ta_lat = random.uniform(min_lat, max_lat)

    pref = categories.copy()
    random.shuffle(pref)

    agents.append({
        'id'         : i,
        'sa_lon'     : round(sa_lon, 6),
        'sa_lat'     : round(sa_lat, 6),
        'ta_lon'     : round(ta_lon, 6),
        'ta_lat'     : round(ta_lat, 6),
        'preference' : pref
    })

def haversine(lon1,lat1,lon2,lat2):
    from math import radians, sin, cos, sqrt, atan2
    R = 6371.0
    lon1,lat1,lon2,lat2 = map(radians, [lon1,lat1,lon2,lat2])
    dlon, dlat = lon2-lon1, lat2-lat1
    a = sin(dlat/2)**2 + cos(lat1)*cos(lat2)*sin(dlon/2)**2
    return 2*R*atan2(sqrt(a), sqrt(1-a))

def calculate_minimum_distance(final_itinerary,agents,df):
    Vi_seq = []
    category_to_pois = {}

    for cat in final_itinerary:
        pois_in_cat = df[df['fclass'] == cat].copy()
        category_to_pois[cat] = pois_in_cat
        Vi_seq.append(pois_in_cat)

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

FairAnchor_GTP_Exact(df, agents)