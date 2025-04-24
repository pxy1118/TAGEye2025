import pickle
from .pyorbbecsdk import Pipeline, Config
from .pyorbbecsdk import OBSensorType, OBAlignMode, OBFormat


def save_camera_params():
    pipeline = Pipeline()
    config = Config()
    try:
        profile_list = pipeline.get_stream_profile_list(
            OBSensorType.COLOR_SENSOR
        )
        color_profile = profile_list.get_video_stream_profile(
            1920, 0, OBFormat.RGB, 30
        )
        config.enable_stream(color_profile)
        profile_list = pipeline.get_stream_profile_list(
            OBSensorType.DEPTH_SENSOR
        )
        assert profile_list is not None
        depth_profile = profile_list.get_video_stream_profile(
            640, 0, OBFormat.Y16, 30
        )
        assert depth_profile is not None
        config.enable_stream(depth_profile)
    except Exception as e:
        print(e)
    config.set_align_mode(OBAlignMode.HW_MODE)

    try:
        pipeline.enable_frame_sync()
    except Exception as e:
        print(e)
    try:
        pipeline.start(config)
    except Exception as e:
        print(e)

    camera_param = pipeline.get_camera_param()
    
    bytes = pickle.dumps(camera_param)
    with open("camera_param.pkl", "wb") as f:
        f.write(bytes)
    pipeline.stop()
    pipeline.close()

    
    