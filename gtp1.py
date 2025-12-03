import pandas as pd
import random
import numpy as np

poi_file = "pofw_Free.csv"          
df = pd.read_csv(poi_file, encoding='latin1')   

df.rename(columns={'Longitude':'lon','Latitude':'lat'}, inplace=True)
print(len(df))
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

borda_count={cat:0 for cat in categories}
for agent in agents:
    itinerary = agent['preference']
    for i in range(k):
        borda_count[itinerary[i]]+=k-i

sorted_categories=sorted(borda_count.items(), 
                           key=lambda x: x[1], reverse=True)

final_itinerary = [item[0] for item in sorted_categories]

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

optimal_pois,total_distance_km=calculate_minimum_distance(final_itinerary,agents,df)

for p in optimal_pois:
    print(f"{p['step']}. [{p['category']}] {p['name']} (osm_id={p['osm_id']})")
    print(f"     → ({p['lon']:.5f}, {p['lat']:.5f})")

print(f"Total group travel distance: {total_distance_km:.1f} km")
