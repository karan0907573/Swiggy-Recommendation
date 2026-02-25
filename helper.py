
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

def prepare_user_vector(encoder,scaler,encoded_df,city,locality, cuisines, rating, cost):
    print(encoder)
    if not locality:
        locality = "unknown"
    encoded_df = encoded_df.drop(columns=['rating_count_scaled'])
    if city == "Any":
        city_vec = np.zeros((1, len(encoder['city_encoder'].get_feature_names_out())))
    else:
        city_vec = encoder['city_encoder'].transform([[city]])
    city_df = pd.DataFrame(
        city_vec,
        columns=encoder['city_encoder'].get_feature_names_out(['main_city'])
    )
    if locality == "unknown":
        locality_vec = np.zeros((1, len(encoder['locality_encoder'].get_feature_names_out())))
    else:
        locality_vec = encoder['locality_encoder'].transform([[locality]])
    locality_df = pd.DataFrame(
        locality_vec,
        columns=encoder['locality_encoder'].get_feature_names_out(['locality'])
    )

    cuisine_vec = encoder['cuisine_encoder'].transform([cuisines])
    cuisine_df = pd.DataFrame(
        cuisine_vec,
        columns=encoder['cuisine_encoder'].classes_
    )
    scaled_values = scaler.transform([[rating,0,cost]])
    num_df = pd.DataFrame([[scaled_values[0][0], scaled_values[0][2]]],
                          columns=['rating_scaled','cost_scaled'])
    user_df = pd.concat([city_df, locality_df, cuisine_df, num_df], axis=1)
    user_df = user_df.reindex(columns=encoded_df.columns, fill_value=0)
    print(user_df)
    for col in user_df.columns:
        print(col)
    return user_df

def get_custom_recommendations(user_vector,encoded_df,clean_df, top_n):
    encoded_df = encoded_df.drop(columns=['rating_count_scaled'])
    scores = cosine_similarity(user_vector, encoded_df).flatten()
    top_indices = scores.argsort()[-top_n:][::-1]
    results = clean_df.iloc[top_indices].copy()
    results['locality'] = results['locality'].replace('unknown', '')
    return results[['name', 'main_city', 'locality', 'cuisine', 'rating', 'cost']]

