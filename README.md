# Dark store predictor

Where should a quick commerce app open its next dark store? Pick Blinkit, Zepto or Instamart, one of 30 Indian cities and a number of stores. The app gives a priority list of areas, with the numbers behind each one.

A dark store is a small warehouse that only packs online orders for fast delivery.

## What it does

- **Where to open next:** ask in plain words ("2 new Blinkit stores in Bangalore") and get a ranked list, a map and data-backed reasons.
- **Store check:** see how an existing store is placed: rivals nearby, distance to the app's own stores, and how busy the area is.
- **How it works:** the method, the test results and the limits.

## Does it work?

Some real stores were hidden, and each method had to find them within 1 km. The model never trained on the city it was tested on.

| Method | Hidden stores found, out of 100 |
|---|---|
| This model | 35 |
| Go where rivals are | 29 |
| Random areas | 9 |

It beat random areas in 29 of 30 cities. It is weaker where an app has few stores.

## How it works

1. Each city is cut into squares 0.5 km wide.
2. Each square is described by nearby rivals, the app's own nearest store, and the shops, offices and food places around it.
3. A gradient boosting model learns where each app already opens stores, using other cities only.
4. The best squares become the list, kept apart from each other and from the app's own stores.
5. Gemini reads the question and explains the list. It never picks a location. An answer with a number that isn't in the data is dropped.

## Limits

- Orders, rent and profit of single stores are not public, so the app doesn't estimate them.
- The store list is from March 2026 and doesn't include Flipkart Minutes.
- A high score means "stores like this usually open in places like this", not "this will make money".

## Run it

```bash
pip install -r requirements.txt
streamlit run app.py
```

The AI parts need a free Gemini key in `.streamlit/secrets.toml` as `GEMINI_API_KEY = "..."`. Without it, everything else still works.

To rebuild the scores (about 4 minutes):

```bash
pip install -r pipeline/requirements.txt
python pipeline/collect_places.py
python pipeline/build.py
```

Run `pytest` to check the app.

## Data

- Dark stores: [Jatin Banga's published list](https://github.com/jatin-dot-py/darkstores), read from the author's repository when the app starts and not copied here.
- Places: [Overture Maps](https://docs.overturemaps.org/guides/places/), December 2026 release.
- The 30 cities: those with the most dark stores in [QuickCommerceMap's city table](https://quickcommercemap.com/dark-stores-by-city).
- Company order averages: [MediaNama](https://www.medianama.com/2026/10/223-blinkit-instamart-order-numbers-profitability-gap/) and [Datum](https://daily.datumintell.com/daily-content/charts/qc-orders-per-store-q4fy26.html).
