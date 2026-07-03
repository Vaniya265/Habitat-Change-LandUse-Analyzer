import streamlit as st
import ee
import folium
import pandas as pd
import numpy as np
from streamlit_folium import st_folium
from sklearn.ensemble import RandomForestClassifier

# -------------------------
# Earth Engine Initialization
# -------------------------
try:
    ee.Initialize(project='landuse-analysis-489611')
except:
    ee.Authenticate()
    ee.Initialize(project='landuse-analysis-489611')

st.title("🌍 AI Habitat Change & Land Use Impact Analyzer")

st.write("Click on the map to analyze vegetation and habitat changes.")

# -------------------------
# Default location
# -------------------------
lat = 28.61
lon = 77.20

# -------------------------
# Create Map
# -------------------------
Map = folium.Map(location=[lat, lon], zoom_start=10)

map_data = st_folium(Map, height=500)

# -------------------------
# When user clicks map
# -------------------------
if map_data and map_data["last_clicked"]:

    lat = map_data["last_clicked"]["lat"]
    lon = map_data["last_clicked"]["lng"]

    st.write("📍 Selected Location:", lat, lon)

    point = ee.Geometry.Point([lon, lat])

    # -------------------------
    # Get Sentinel Image
    # -------------------------
    image = (
        ee.ImageCollection("COPERNICUS/S2_SR")
        .filterBounds(point)
        .filterDate("2023-01-01", "2023-12-31")
        .sort("CLOUDY_PIXEL_PERCENTAGE")
        .first()
    )

    # -------------------------
    # Satellite layer
    # -------------------------
    rgb_vis = {
        "min": 0,
        "max": 3000,
        "bands": ["B4", "B3", "B2"]
    }

    tile = image.getMapId(rgb_vis)

    Map = folium.Map(location=[lat, lon], zoom_start=11)

    folium.TileLayer(
        tiles=tile["tile_fetcher"].url_format,
        attr="Google Earth Engine",
        name="Satellite"
    ).add_to(Map)

    # -------------------------
    # NDVI Layer
    # -------------------------
    ndvi = image.normalizedDifference(["B8", "B4"]).rename("NDVI")

    ndvi_vis = {
        "min": -1,
        "max": 1,
        "palette": ["blue", "white", "green"]
    }

    ndvi_tile = ndvi.getMapId(ndvi_vis)

    folium.TileLayer(
        tiles=ndvi_tile["tile_fetcher"].url_format,
        attr="NDVI",
        name="NDVI"
    ).add_to(Map)

    st_folium(Map, height=500)

    # -------------------------
    # NDVI value at point
    # -------------------------
    ndvi_value = ndvi.reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=point,
        scale=10
    ).get("NDVI").getInfo()

    st.subheader("🌱 Vegetation Health")

    if ndvi_value > 0.6:
        st.success("Dense Forest")

    elif ndvi_value > 0.3:
        st.info("Moderate Vegetation")

    elif ndvi_value > 0:
        st.warning("Sparse Vegetation")

    else:
        st.error("Water / Non vegetation")

    st.write("NDVI Value:", round(ndvi_value,3))

    # -------------------------
    # AI Land Classification
    # -------------------------
    st.subheader("🤖 AI Land Classification")

    training_data = np.array([
        [1000,1200,1300,4000],
        [2000,2100,2200,1000],
        [500,600,700,200],
        [1500,1600,1700,3500]
    ])

    labels = ["Forest","Urban","Water","Agriculture"]

    model = RandomForestClassifier()
    model.fit(training_data, labels)

    pixel = image.sample(region=point, scale=10).first().getInfo()

    bands = pixel["properties"]

    feature = [[
        bands["B2"],
        bands["B3"],
        bands["B4"],
        bands["B8"]
    ]]

    prediction = model.predict(feature)

    st.write("Predicted Land Type:", prediction[0])

    # -------------------------
    # Habitat Change Detection
    # -------------------------
    st.subheader("📊 Habitat Change")

    past_image = (
        ee.ImageCollection("COPERNICUS/S2_SR")
        .filterBounds(point)
        .filterDate("2018-01-01", "2018-12-31")
        .sort("CLOUDY_PIXEL_PERCENTAGE")
        .first()
    )

    past_ndvi = past_image.normalizedDifference(["B8","B4"]).rename("NDVI")

    past_ndvi_value = past_ndvi.reduceRegion(
        reducer=ee.Reducer.mean(),
        geometry=point,
        scale=10
    ).get("NDVI").getInfo()

    st.write("Past NDVI (2018):", round(past_ndvi_value,3))
    st.write("Current NDVI (2023):", round(ndvi_value,3))

    change = ndvi_value - past_ndvi_value

    if change < -0.2:
        st.error("⚠ Habitat Loss Detected")

    elif change > 0.2:
        st.success("Vegetation Increased")

    else:
        st.info("No major vegetation change")

    # -------------------------
    # Deforestation Detection
    # -------------------------
    if past_ndvi_value > 0.6 and ndvi_value < 0.3:
        st.error("🚨 Possible Deforestation")

    # -------------------------
    # NDVI Trend Graph
    # -------------------------
    st.subheader("📈 NDVI Trend")

    years = ["2018","2019","2020","2021","2022","2023"]

    ndvi_values = []

    for y in years:

        img = (
            ee.ImageCollection("COPERNICUS/S2_SR")
            .filterBounds(point)
            .filterDate(f"{y}-01-01", f"{y}-12-31")
            .sort("CLOUDY_PIXEL_PERCENTAGE")
            .first()
        )

        nd = img.normalizedDifference(["B8","B4"]).rename("NDVI")

        val = nd.reduceRegion(
            reducer=ee.Reducer.mean(),
            geometry=point,
            scale=10
        ).get("NDVI").getInfo()

        ndvi_values.append(val)

    df = pd.DataFrame({
        "Year": years,
        "NDVI": ndvi_values
    })

    if None not in ndvi_values:
        st.line_chart(df.set_index("Year"))
    else:
        st.warning("Not enough satellite data for trend graph.")