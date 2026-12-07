import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns   
from sklearn.ensemble import RandomForestClassifier
from sklearn import metrics
from sklearn.model_selection import train_test_split


def data_analysis(data_set):


    df = pd.read_csv(data_set, delimiter=',', low_memory=False) 

    df = df.rename(columns ={"adr": "price_per_night"})

    values0, values1 = df['is_canceled'].value_counts()
    percentage0, percentage1 = df['is_canceled'].value_counts(normalize=True)


    #First create a column called "Booked through company" with 0 and 1 ,0 for no and 1 for yes.
    #Then drop company column since it has 94.3% missing values
    df["has_company"] = df["company"].notnull().astype(int)
    df = df.drop(columns=['company'])

    # Fill missing values in agent column with 0 since it is a categorical variable
    df['agent'] = df['agent'].fillna(0).astype(str)

    # Fill missing values in country column with 'Unknown'
    df['country'] = df['country'].fillna('Unknown')

    # Fill missing values in children column with 0 since it's less than 1%
    df['children'] = df['children'].fillna(0).astype(int)


    negative = (df["price_per_night"] < 0).sum()
    too_high = (df["price_per_night"] > 1000).sum()
    zero = (df["price_per_night"] == 0).sum()


    # Now drop the rows with 0, negative, and too high prices
    df = df[(df["price_per_night"] >= 0) & (df["price_per_night"] <= 1000)]


    # Dropping: 
    # reservation_status takes the values Canceled / Check-Out / No-Show. It is the answer. 
    # reservation_status_date is the date that status was set, so it’s only known after the outcome. 
    # assigned_room_type is decided at check-in, which is after the booking.
    df = df.drop(columns=['reservation_status', 'reservation_status_date','assigned_room_type'])


    # creating a total night column by adding the number of weekend nights and the number of week nights
    df['total_nights']= df['stays_in_weekend_nights'] + df['stays_in_week_nights']

    # Guest-related features
    df["total_guests"] = (
    df["adults"] + df["children"] + df["babies"]
)

    df["weekend_share"] = (
    df["stays_in_weekend_nights"] /
    (df["stays_in_weekend_nights"] + df["stays_in_week_nights"]).replace(0, 1)
)

    # Boolean flags
    df["has_kids"] = (
    (df["children"] + df["babies"]) > 0
    ).astype(int)

    df["has_parking"] = (
    df["required_car_parking_spaces"] > 0
    ).astype(int)

    df["has_prev_cancellation"] = (
    df["previous_cancellations"] > 0
    ).astype(int)

    df["has_booking_changes"] = (
    df["booking_changes"] > 0
    ).astype(int)

    df["zero_night_stay"] = (
    (df["stays_in_week_nights"] + df["stays_in_weekend_nights"]) == 0
    ).astype(int)


    # Group countries that represent less than 1% of booking into a single category called "Other"
    n = 0.01*len(df)
    counts = df['country'].value_counts()
    rare_countries = counts[counts < n].index
    df['country'] = df['country'].replace(rare_countries, 'Other')

    # Creating a new column called "arrival_week_of_month", using "arrival_date_day_of_month" to know which week of the month the arrival date falls into.
    df["arrival_week_of_month"] = ((df["arrival_date_day_of_month"] - 1) // 7 + 1).clip(upper=4)
    # and dropping the "arrival_date_day_of_month" column since for example week of 52 means the same as first week of month .

    return df

