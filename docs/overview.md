# OVERVIEW

---

## Introduction

### Hotel Booking Cancellation Prediction Machine Learning Model

This is a Machine Learning Model where we use data from two Portugal hotels (Resort Hotel or City Hotel) from **07/01/2015** to **08/31/2017** to predict which booking is cancelled and how much revenue loss is associated with that.

We are using **python(sklearn)** to write six models namely **Logistic regression, Random Forests, KNN , Gradient Boosting , XG Boost and Catboost and also Soft Voting.** We also did hyper parameter tuning on the models and calibration for some of them.

We are addressing a severe problem in the hotel industry. A lot of rooms are cancelled, and the hotel never knows which of their potential customers will show up or not. They do not know if overbooking is better and risk harming the customer relation or keeping it safe and loosing potential revenue in case the customer cancels. To combat this, our ML Model predict whether or not a hotel booking is cancelled and what revenue is at risk.

Revenue profit is the strongest driver of a business. In dynamics environment like hotels, it can be quite challenging to maximize profits when there are so many variables at play. Increases in revenues enables the hotel to employ more and give a better customer experience.

---

## Business Understanding

The intended user is the Hotel Manager who will use our results to take decisions which can be contacting the customer who are likely to cancel, send them a reminder email , offer them incentives or possibility to deposit.

---

## Dataset Overview

**Source:** [Hotel booking demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand)

The dataset is an open License dataset sourced from Kaggle. There are 119390 entries and 32 features. Our target variable y is ‘is_canceled’.

Percentage of canceled bookings: 37.0%
Percentage of not canceled bookings: 63.0%

### Feature Description

| Feature | Description |
|---|---|
| **hotel** | One of the hotels is a resort hotel and the other is a city hotel. |
| **is_canceled      lead_time** | Value indicating if the booking was canceled (1) or not (0). |
| **arrival_date_year** | Year of arrival date. |
| **arrival_date_month** | Month of arrival date with 12 categories: “January” to “December”. |
| **arrival_date_week_number** | Week number of the arrival date. |
| **arrival_date_day_of_month** | Day of the month of the arrival date. |
| **stays_in_weekend_nights** | Number of weekend nights (Saturday or Sunday) the guest stayed or booked to stay at the hotel. |
| **stays_in_week_nights** | Number of week nights (Monday to Friday) the guest stayed. |
| **adults** | Number of adults |
| **children** | Number of Childern |
| **babies** | Number of Babies |
| **meal** | BB – Bed & Breakfast |
| **country** | Country of origin. |
| **market_segment** | Market segment designation. In categories, the term “TA” means “Travel Agents” and “TO” means “Tour Operators” |
| **distribution_channel** | Booking distribution channel. The term “TA” means “Travel Agents” and “TO” means “Tour Operators” |
| **is_repeated_guest** | Value indicating if the booking name was from a repeated guest (1) or not (0) |
| **previous_cancellations** | Number of previous bookings that were cancelled by the customer prior to the current booking |
| **previous_bookings_not_canceled** | Number of previous bookings not cancelled by the customer prior to the current booking |
| **reserved_room_type** | Code of room type reserved. Code is presented instead of designation for anonymity reasons. |
| **assigned_room_type** | Code for the type of room assigned to the booking. Sometimes the assigned room type differs from the reserved room type due to hotel operation reasons (e.g. overbooking) or by customer request. Code is presented instead of designation for anonymity reasons |
| **booking_changes** | Number of changes/amendments made to the booking. |
| **deposit_type** | No Deposit – no deposit was made; Non Refund – a deposit was made in the value of the total stay cost; Refundable – a deposit was made with a value under the total cost of stay. |
| **agent** | ID of the travel agency that made the booking |
| **company** | ID of the company/entity that made the booking or responsible for paying the booking. ID is presented instead of designation for anonymity reasons |
| **days_in_waiting_list** | Number of days the booking was in the waiting list before it was confirmed to the customer |
| **customer_type** | Group – when the booking is associated to a group; Transient – when the booking is not part of a group or contract, and is not associated to other transient booking; Transient-party – when the booking is transient, but is associated to at least other transient booking |
| **adr** | Average Daily Rate (Calculated by dividing the sum of all lodging transactions by the total number of staying nights) |
| **required_car_parking_spaces** | Number of car parking spaces required by the customer |
| **total_of_special_requests** | Number of special requests made by the customer (e.g. twin bed or high floor) |
| **reservation_status** | Check-Out – customer has checked in but already departed; No-Show – customer did not check-in and did inform the hotel of the reason why |
| **reservation_status_date** | Date at which the last status was set. This variable can be used in conjunction with the ReservationStatus to understand when was the booking canceled or when did the customer checked-out of the hotel |

---

## Methodology

We Arushi, Matina and Alvard worked cohesively in a team. Arushi did Logistic Regression and Gradient Boosting. Matina did Random Forest and XG Boost and Alvard did KNN and Cat Boost. All decisions were taken after collective discussions. We helped each other with individual work and explored git operations together for the first time : )

### Data Splitting

We took the most recent 20% of the data as the test set and the next recent 20% as validation set, and the remaining 60% as the training set.

| Set | Rows | Period |
|---|---|---|
| Train | 71,632 | 2015-07-01 → 2016-11-07 |
| Validation | 23,878 | 2016-11-07 → 2017-04-22 |
| Test | 23,878 | 2017-04-22 → 2017-08-31 |

The validation set is used for tuning hyperparameters, choosing decision thresholds, and calibration.

---

## Limitations

- The dataset has no Booking_ID so we do not know If a booking is duplicate or not.
- Ø  Final model limitation.
