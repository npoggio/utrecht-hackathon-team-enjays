"""Streamlit tab: map detected doors onto 3DBAG buildings and show examples.

Used by demo.py. Takes the detections from the "Entrance detection" tab, raycasts each
door from the plane's camera onto the 3DBAG LoD2.2 walls (door_pipeline), and shows:
  - summary numbers (doors on walls, buildings with doors, filtered detections),
  - an overview 3D map of all buildings with doors,
  - a gallery of examples: photo crop | 3D view from the plane's direction | facts.

The camera pose is looked up by the uploaded file's name (BESTANDSNAAM in the GeoPackage).
"""
import ast
import math

import numpy as np
import pandas as pd
import pydeck as pdk
import streamlit as st
from PIL import ImageDraw

import door_pipeline as dp
import projection_batch as pb
from bag_addresses import add_addresses
from demo_preload import find_camera, get_cameras, show_progress

TEAL = [45, 212, 191]
ORANGE = [251, 146, 60]
SLATE = [100, 116, 139]
RED = [239, 68, 68]


# --- Cached resources -------------------------------------------------------------

@st.cache_resource
def building_cache():
    """Decoded 3DBAG areas, shared across reruns so each area is decoded only once."""
    return {}


@st.cache_resource
def bag_session():
    return pb.make_session()


# --- Mapping ----------------------------------------------------------------------

def heading_deg(cam_x, cam_y, x, y):
    """Compass heading from the camera towards (x, y)."""
    return math.degrees(math.atan2(x - cam_x, y - cam_y)) % 360


def map_detections(dets, camera, session, buildings, progress=None):
    """Raycast every detection onto 3DBAG walls. No Streamlit calls: also runs in the
    background preload thread."""
    rows = dp.geolocate_detections(dets, camera, [-1], session, buildings,
                                   progress=progress)
    df = pd.DataFrame(rows)
    if "rd_x" in df:
        df["heading"] = [heading_deg(camera.X, camera.Y, x, y) if pd.notna(x) else np.nan
                         for x, y in zip(df.rd_x, df.rd_y)]
    return df


def load_footprints(mapped, session):
    """3DBAG footprint (LoD0) + ground/roof height per building, from the disk cache.
    No Streamlit calls: also runs in the background preload thread."""
    bboxes = {ast.literal_eval(b) for b in mapped.get("bbox", pd.Series(dtype=str)).dropna()}
    footprints = {}
    for bbox in bboxes:
        for page in pb.fetch_pages(bbox, dp.BAG_CACHE, session):
            for feature in page.get("features", []):
                bid = feature["id"]
                if bid in footprints:
                    continue
                vertices = pb.decode_vertices(feature, page)
                attrs = feature["CityObjects"].get(bid, {}).get("attributes", {})
                ring = next((vertices[g["boundaries"][0][0]]
                             for co in feature["CityObjects"].values()
                             for g in co.get("geometry", []) if str(g.get("lod")) == "0"), None)
                if ring is None:
                    continue
                ground = attrs.get("b3_h_maaiveld") or 0.0
                roof = attrs.get("b3_h_dak_70p") or attrs.get("b3_h_dak_max") or ground + 6
                footprints[bid] = dict(ring=ring[:, :2], centre=ring[:, :2].mean(axis=0),
                                       ground=float(ground), roof=float(roof),
                                       year=attrs.get("oorspronkelijkbouwjaar"))
    return footprints


# --- 3D map helpers ----------------------------------------------------------------

def building_rows(footprints, ids, colour_of):
    rows = []
    for bid in ids:
        fp = footprints[bid]
        lon, lat = pb.RD_TO_WGS84.transform(fp["ring"][:, 0], fp["ring"][:, 1])
        rows.append(dict(polygon=[[a, b, fp["ground"]] for a, b in zip(lon, lat)],
                         height=max(fp["roof"] - fp["ground"], 1.0),
                         colour=colour_of(bid), label=bid.rsplit(".", 1)[-1]))
    return rows


def door_rows(doors, ray_length=25.0):
    rows = []
    for d in doors.itertuples():
        # A short piece of the ray back towards the camera, to show the viewing direction.
        back = np.radians(d.heading + 180)
        dx, dy = ray_length * math.sin(back) * 0.7, ray_length * math.cos(back) * 0.7
        lon2, lat2 = pb.RD_TO_WGS84.transform(d.rd_x + dx, d.rd_y + dy)
        rows.append(dict(position=[d.longitude, d.latitude, d.nap_z],
                         ray_end=[lon2, lat2, d.nap_z + ray_length * 0.7],
                         label=f"{d.conf:.0%} door, building {str(d.building_id).rsplit('.', 1)[-1]}"))
    return rows


def deck(buildings, doors, lat, lon, zoom, bearing, pitch=55, point_radius=1.2):
    layers = [
        pdk.Layer("PolygonLayer", buildings, get_polygon="polygon", get_fill_color="colour",
                  get_elevation="height", extruded=True, wireframe=True, opacity=0.85,
                  get_line_color=[30, 41, 59], pickable=True),
        pdk.Layer("LineLayer", doors, get_source_position="position",
                  get_target_position="ray_end", get_color=RED, get_width=2),
        pdk.Layer("ScatterplotLayer", doors, get_position="position", get_fill_color=RED,
                  get_radius=point_radius, radius_min_pixels=4, pickable=True),
    ]
    view = pdk.ViewState(latitude=lat, longitude=lon, zoom=zoom, pitch=pitch, bearing=bearing)
    return pdk.Deck(layers=layers, initial_view_state=view, map_style=None,
                    tooltip={"text": "{label}"})


def crop_with_box(original, d, pad=60):
    w, h = original.size
    box = (max(0, int(d.x1) - pad), max(0, int(d.y1) - pad),
           min(w, int(d.x2) + pad), min(h, int(d.y2) + pad))
    crop = original.crop(box).copy()
    ImageDraw.Draw(crop).rectangle((d.x1 - box[0], d.y1 - box[1], d.x2 - box[0], d.y2 - box[1]),
                                   outline="#EF4444", width=3)
    return crop


def bag3d_url(d, camera, back=150, up=120):
    """3DBAG viewer centred on the hit, camera placed on the plane's side of the wall."""
    dx, dy = camera.X - d.rd_x, camera.Y - d.rd_y
    n = math.hypot(dx, dy) or 1
    return (f"https://3dbag.nl/en/viewer?basemap=standaard&lod=lod22&rdx={d.rd_x:.2f}"
            f"&rdy={d.rd_y:.2f}&ox={back * dx / n:.0f}&oy={back * dy / n:.0f}&oz={up}")


# --- The tab ------------------------------------------------------------------------

def render_bag_tab(original, uploaded_image, job, confidence):
    st.header("3D BAG mapping")
    st.write(
        "Each detected entrance is turned into a ray from the aircraft's camera "
        "(position and orientation from the flight data) through the door's pixel. "
        "Where that ray first hits a 3DBAG LoD2.2 building wall is the entrance's "
        "real-world location, building and address."
    )

    if job is None or job.file_id != uploaded_image.file_id:
        st.info("Upload a photo to start; its entrances are mapped here.")
        return
    if job.detections is None:
        if job.error:
            st.error(f"Entrance detection failed: {job.error}")
            return
        st.info("Entrance detection is still running in the background; "
                "mapping onto 3DBAG starts as soon as it finishes.")
        show_progress(job, lambda: job.detections is not None)
        return
    dets = job.detections[job.detections.conf >= confidence]
    if dets.empty:
        st.warning("No entrances were detected at this confidence threshold, "
                   "so there is nothing to map.")
        return

    camera = job.camera
    if camera is None:
        if not job.mapping_finished:
            show_progress(job, lambda: job.mapping_finished)
            return
        names = get_cameras().BESTANDSNAAM.tolist()
        st.warning(f"'{uploaded_image.name}' does not match an image in the flight data. "
                   "Pick which photo this is to use its camera position:")
        name = st.selectbox("Photo (BESTANDSNAAM)", names)
        camera = get_cameras()[get_cameras().BESTANDSNAAM == name].iloc[0]
    st.caption(f"Camera: {camera.BESTANDSNAAM} at RD ({camera.X:,.0f}, {camera.Y:,.0f}), "
               f"{camera.Z:,.0f} m above NAP")

    if job.camera is not None:
        # Preloaded in the background right after the upload
        if job.mapped is None and job.error:
            st.error(f"Mapping onto 3DBAG failed: {job.error}")
            return
        if job.mapped is None:
            st.info("Mapping entrances onto 3DBAG buildings in the background...")
            show_progress(job, lambda: job.mapped is not None or job.mapping_finished)
            return
        all_mapped, footprints = job.mapped, job.footprints
    else:
        # Photo not in the flight data: map on demand with the camera picked above
        map_key = (job.file_id, camera.BESTANDSNAAM)
        if st.session_state.get("bag_key") != map_key:
            if not st.button("Map entrances to 3D BAG buildings"):
                return
            bar = st.progress(0.0, text="Raycasting doors onto 3DBAG buildings...")
            all_mapped = map_detections(
                job.detections, camera, bag_session(), building_cache(),
                progress=lambda done, total: bar.progress(
                    done / total, text=f"Raycasting doors onto 3DBAG buildings... {done}/{total}"))
            bar.empty()
            with st.spinner("Loading building footprints..."):
                footprints = load_footprints(all_mapped, bag_session())
            st.session_state.update(bag_key=map_key, bag_mapped=all_mapped,
                                    bag_footprints=footprints)
        all_mapped = st.session_state["bag_mapped"]
        footprints = st.session_state["bag_footprints"]

    # Everything was mapped at the lowest threshold; the slider filters
    mapped = all_mapped[all_mapped.conf >= confidence]
    doors = mapped[mapped.status == "wall_candidate"].copy()
    doors = doors[doors.building_id.isin(footprints)]

    # --- Summary numbers
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Detected entrances", len(mapped))
    c2.metric("Mapped onto a building wall", len(doors),
              f"{len(doors) / len(mapped):.0%}" if len(mapped) else None, delta_color="off")
    c3.metric("Buildings with an entrance", doors.building_id.nunique())
    c4.metric("Filtered out (roof / no hit)", len(mapped) - len(doors))
    st.caption("Detections whose ray hits a roof or no building at all are dropped: "
               "an entrance has to sit on a wall that faces the camera.")

    if doors.empty:
        st.warning("No entrance was mapped onto a building wall.")
        return

    # --- Overview map
    st.subheader("All mapped entrances")
    door_buildings = set(doors.building_id)
    lo = doors[["rd_x", "rd_y"]].min().values - 40
    hi = doors[["rd_x", "rd_y"]].max().values + 40
    nearby = [b for b, fp in footprints.items()
              if (lo <= fp["centre"]).all() and (fp["centre"] <= hi).all()][:4000]
    st.pydeck_chart(
        deck(building_rows(footprints, nearby, lambda b: TEAL if b in door_buildings else SLATE),
             door_rows(doors), doors.latitude.mean(), doors.longitude.mean(),
             zoom=16, bearing=float(doors.heading.median()), pitch=50, point_radius=2),
        height=520)
    st.caption("Teal: buildings with at least one detected entrance. Red: entrance locations, "
               "with a short piece of the camera ray. Viewed from the aircraft's direction.")

    # --- Examples
    st.subheader("Examples")
    n = st.slider("Number of examples", 1, 12, 6)
    examples = (doors.sort_values("conf", ascending=False)
                .drop_duplicates("building_id").head(n).reset_index(drop=True))
    with st.spinner("Looking up BAG addresses..."):
        examples = add_addresses(examples)

    for i, d in examples.iterrows():
        title = (f"{d.nearest_address} · {d.postcode}" if isinstance(d.nearest_address, str)
                 else "building without an address (shed, garage or annex)")
        st.markdown(f"**Example {i + 1}: {title}**")
        left, middle, right = st.columns([1, 2, 1.3])
        with left:
            st.image(crop_with_box(original, d), caption="Detection in the photo",
                     width="stretch")
        with middle:
            fp_centre = np.array([d.rd_x, d.rd_y])
            local = [b for b, fp in footprints.items()
                     if np.hypot(*(fp["centre"] - fp_centre)) < 70]
            st.pydeck_chart(
                deck(building_rows(footprints, local,
                                   lambda b: ORANGE if b == d.building_id else SLATE),
                     door_rows(examples.iloc[[i]]), d.latitude, d.longitude,
                     zoom=18.6, bearing=float(d.heading), pitch=60),
                height=300)
        with right:
            fp = footprints[d.building_id]
            st.markdown(
                f"- **Building:** `{str(d.building_id).rsplit('.', 1)[-1]}`"
                + (f" (built {fp['year']})" if fp.get("year") else "") + "\n"
                f"- **Addresses in building:** {int(d.n_addresses) if pd.notna(d.n_addresses) else '?'}\n"
                f"- **RD New:** {d.rd_x:,.1f}, {d.rd_y:,.1f}\n"
                f"- **Height:** {d.nap_z:.1f} m NAP (ground {fp['ground']:.1f} m)\n"
                f"- **GPS:** {d.latitude:.6f}, {d.longitude:.6f}\n"
                f"- **Confidence:** {d.conf:.0%} · **distance from camera:** {d.distance_m:,.0f} m\n"
                f"- [Google Maps](https://www.google.com/maps/search/?api=1&query={d.latitude:.7f},{d.longitude:.7f})"
                f" · [3DBAG viewer]({bag3d_url(d, camera)})"
            )
        st.divider()

    # --- Tables and download
    with st.expander("Entrances per building"):
        per_building = (doors.groupby("building_id")
                        .agg(entrances=("conf", "size"), mean_confidence=("conf", "mean"),
                             mean_height_nap=("nap_z", "mean"))
                        .sort_values("entrances", ascending=False).reset_index())
        st.dataframe(per_building, width="stretch")

    with st.expander("All mapped entrances"):
        cols = ["building_id", "conf", "rd_x", "rd_y", "nap_z", "latitude", "longitude",
                "distance_m", "u", "v"]
        st.dataframe(doors[cols], width="stretch")

    st.download_button("Download mapped entrances (CSV)",
                       dp.add_maps_url(doors.drop(columns=["heading"])).to_csv(index=False),
                       file_name=f"{camera.BESTANDSNAAM}_mapped_entrances.csv", mime="text/csv")
