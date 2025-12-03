import pandas as pd
import random
import numpy as np

poi_file = "pofw_Free.csv"          
df = pd.read_csv(poi_file, encoding='latin1')   
df=df.iloc[:1000]
df.rename(columns={'Longitude':'lon','Latitude':'lat'}, inplace=True)
categories = df['fclass'].unique().tolist()
k = len(categories)

min_lon = df['lon'].min()
max_lon = df['lon'].max()
min_lat = df['lat'].min()
max_lat = df['lat'].max()
print(categories)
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

all_solutions = []
i=0
for idx, order in enumerate(permutations(categories)): 
    i+=1
    if i>100:
        break
    optimal_pois, total_distance = calculate_minimum_distance(order, agents, df)
    
    min_u, tot_kem, nash = compute_fairness_metrics(optimal_pois, order, agents)

    all_solutions.append({
        'order': order,
        'total_distance_km': round(total_distance, 1),
        'min_utility': round(min_u, 3),
        'total_kemeny': tot_kem,
        'nash_welfare': round(nash, 3),
        'path': ' | '.join([f"{p['name']} ({p['category']})" for p in optimal_pois]),
 
        'osm_ids': [p['osm_id'] for p in optimal_pois]
    })
    print(f" → Dist={total_distance:.1f}km, MinU={min_u:.3f}, Nash={nash:.3f}")
def dominates(s1, s2):
    return (s1['total_distance_km'] <= s2['total_distance_km'] and
            s1['min_utility'] >= s2['min_utility'] and
            s1['total_kemeny'] <= s2['total_kemeny'] and
            s1['nash_welfare'] >= s2['nash_welfare'] and
            (s1['total_distance_km'] < s2['total_distance_km'] or
             s1['min_utility'] > s2['min_utility'] or
             s1['total_kemeny'] < s2['total_kemeny'] or
             s1['nash_welfare'] > s2['nash_welfare']))

pareto_front = []
for s in all_solutions:
    if not any(dominates(other, s) for other in all_solutions if other is not s):
        pareto_front.append(s)

pareto_df = pd.DataFrame(pareto_front)
pareto_df = pareto_df.sort_values('min_utility', ascending=False)

print("\n" + "="*100)
print("EXACT ENUMERATION COMPLETE: PARETO-OPTIMAL FRONT")
if len(pareto_front) == 0:
    print("No solutions found.")
else:
    for _, sol in pareto_df.iterrows():
        print(f"Order: {sol['order']}")
        print(f"Path : {sol['path']}")
        print(f"Distance: {sol['total_distance_km']} km | Min Utility: {sol['min_utility']} | "
              f"Kemeny: {sol['total_kemeny']} | Nash: {sol['nash_welfare']}")
        print("-" * 70)

print(f"\nFound {len(pareto_front)} Pareto-optimal solutions out of {len(all_solutions)} total.")
print(f"Best Min Utility: {pareto_df['min_utility'].max():.3f}")
print(f"Best Distance: {pareto_df['total_distance_km'].min():.1f} km")

pd.DataFrame(all_solutions).to_csv("all_itineraries_fairness.csv", index=False)
pareto_df.to_csv("pareto_front_fairness.csv", index=False)
print("\nSaved:")
print("  → all_itineraries_fairness.csv")
print("  → pareto_front_fairness.csv")