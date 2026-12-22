import os
from pathlib import Path
import subprocess
import tempfile
import tomllib

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]


def test_workers_build_locally_and_main_has_build_tools():
    services = yaml.safe_load((REPO_ROOT / "docker/docker-compose.yml").read_text())["services"]
    for name in ("lerobot", "groot", "abot", "lingbot_vla", "rldx"):
        assert services[name]["pull_policy"] == "never"
        assert "build" in services[name]
    assert services["cyclo_intelligence"].get("pull_policy") != "never"
    for arch in ("amd64", "arm64"):
        assert "    docker-buildx \\\n" in (REPO_ROOT / f"docker/Dockerfile.{arch}").read_text()


def test_worker_healthcheck_rejects_down_normally_up_and_status_errors():
    states = (
        ("up (pid 123) 4 seconds", "true", "0", True),
        ("down (exitcode 1) 4 seconds, normally up", "false", "0", False),
        ("s6-svstat: unable to read supervise/status", "", "1", False),
    )
    for backend in ("lerobot", "groot"):
        for arch in ("amd64", "arm64"):
            path = REPO_ROOT / f"cyclo_brain/policy/{backend}/Dockerfile.{arch}"
            contents = path.read_text()
            command = next(line.strip() for line in contents.splitlines()
                           if "/run/service/engine-process" in line)
            command = command.removeprefix("&& ").removesuffix(" \\")
            assert "test -s /run/cyclo/engine-process.ready" in contents
            for raw, structured, exit_code, healthy in states:
                result = subprocess.run(
                    ["bash", "-c", '''
svstat() {
    if [ "$1" = "-o" ]; then printf '%s\\n' "$STRUCTURED_STATE";
    else printf '%s\\n' "$RAW_STATE"; fi
    return "$STAT_EXIT"
}
S6_SVSTAT=svstat
''' + command],
                    env={**os.environ, "RAW_STATE": raw,
                         "STRUCTURED_STATE": structured, "STAT_EXIT": exit_code},
                    capture_output=True, text=True,
                )
                assert (result.returncode == 0) == healthy, (path, raw, result.stderr)


def test_arm64_build_pip_ignores_inherited_index_configuration():
    contents = (REPO_ROOT / "docker/Dockerfile.arm64").read_text()
    commands = [
        line.removeprefix("RUN ").removesuffix(" \\")
        for line in contents.splitlines()
        if line.startswith("RUN ") and "pip install" in line
    ]
    assert len(commands) == 4
    for command in commands:
        result = subprocess.run(
            ["bash", "-c", 'pip() { printf "%s" "$PIP_CONFIG_FILE"; }; ' + command],
            env={**os.environ, "PIP_CONFIG_FILE": "/inherited/pip.conf"},
            capture_output=True,
            text=True,
            check=True,
        )
        assert result.stdout == "/dev/null"
    assert "ENV PIP_CONFIG_FILE" not in contents


def test_lerobot_inference_inputs_defaults_and_editable_mount():
    source = "cyclo_brain/policy/lerobot/configs/"
    for arch in ("amd64", "arm64"):
        contents = (REPO_ROOT / f"cyclo_brain/policy/lerobot/Dockerfile.{arch}").read_text()
        assert f"COPY {source} /app/configs/" in contents
        assert "COPY cyclo_brain/policy/common/runtime/inference_inputs/ /policy_runtime/inference_inputs/" in contents
    compose = yaml.safe_load((REPO_ROOT / "docker/docker-compose.yml").read_text())
    mount = f"../{source}inference_inputs:/app/configs/inference_inputs:ro"
    assert mount in compose["services"]["lerobot"]["volumes"]
    assert mount not in compose["services"]["groot"]["volumes"]
    assert (REPO_ROOT / source / "inference_inputs").is_dir()


def test_policy_workers_retain_zenoh_shm_memlock_limit():
    compose = yaml.safe_load((REPO_ROOT / "docker" / "docker-compose.yml").read_text())
    services = compose["services"]
    runtime_limit = services["cyclo_intelligence"]["ulimits"]["memlock"]
    assert runtime_limit >= 48 * 1024 * 1024
    for name in ("lerobot", "groot"):
        worker = services[name]
        assert worker["ipc"] == "host"
        assert worker["ulimits"]["memlock"] == runtime_limit, (
            f"{name} must retain memlock for Zenoh SHM after removing control-loop privileges"
        )


def test_lerobot_external_training_adapter_is_installed_and_mounted():
    source = "cyclo_brain/policy/lerobot/extensions"
    for arch in ("amd64", "arm64"):
        contents = (REPO_ROOT / f"cyclo_brain/policy/lerobot/Dockerfile.{arch}").read_text()
        assert f"COPY {source}/ /app/extensions/" in contents
        assert "pip install --no-deps --no-build-isolation -e /app/extensions" in contents
        assert "install.py --profile inference" in contents
    profile = tomllib.loads((REPO_ROOT / "cyclo_brain/policy/lerobot/dependency_profile/dependencies.toml").read_text())
    assert "training" in profile["profiles"]["inference"]["features"]
    services = yaml.safe_load((REPO_ROOT / "docker/docker-compose.yml").read_text())["services"]
    assert f"../{source}:/app/extensions:ro" in services["lerobot"]["volumes"]
    assert not any("/app/extensions" in mount for mount in services["groot"]["volumes"])


def test_main_dockerfiles_install_compose_v2():
    for dockerfile in (
        REPO_ROOT / "docker" / "Dockerfile.arm64",
        REPO_ROOT / "docker" / "Dockerfile.amd64",
    ):
        contents = dockerfile.read_text()

        assert "docker-compose-v2" in contents, (
            f"{dockerfile.name} must install docker-compose-v2 so "
            "supervisor_api can recreate policy containers with docker compose"
        )


def test_compose_uses_a_source_workspace_and_readonly_worker_sources():
    compose = yaml.safe_load((REPO_ROOT / "docker/docker-compose.yml").read_text())
    services = compose["services"]
    main_mounts = services["cyclo_intelligence"]["volumes"]
    assert {
        "type": "bind", "source": "..",
        "target": "/root/ros2_ws/src/cyclo_intelligence",
        "bind": {"create_host_path": False},
    } in main_mounts
    for name in ("urdf", "ffw_description", "open_manipulator_description"):
        assert (
            f"../shared/shared/robot_configs/{name}:/usr/share/nginx/html/urdf/{name}:ro"
        ) in main_mounts
    for backend in ("lerobot", "groot"):
        mounts = services[backend]["volumes"]
        assert f"../cyclo_brain/policy/{backend}/{backend}_engine:/app/{backend}_engine:ro" in mounts
        assert "../cyclo_brain/policy/common/runtime:/policy_runtime:ro" in mounts
        assert "../cyclo_brain/policy/common/catalog:/catalog:ro" in mounts
        assert "../cyclo_brain/sdk/robot_client:/robot_client_sdk:ro" in mounts
        source_targets = []
        for mount in mounts:
            if not mount.startswith("../"):
                continue
            source, target, mode = mount.split(":")
            assert (REPO_ROOT / "docker" / source).exists(), source
            assert mode == "ro"
            assert target not in ("/lerobot", "/gr00t", "/app", "/etc/s6-overlay/s6-rc.d")
            source_targets.append(Path(target))
        # No nested mounts may require creating paths in a read-only source.
        assert not any(a in b.parents for a in source_targets for b in source_targets)
    assert not (REPO_ROOT / "docker" / "docker-compose.dev.yml").exists()


def test_main_images_link_runtime_sdk_and_supervisor_to_one_source_tree():
    root = "${COLCON_WS}/src/cyclo_intelligence"
    for arch in ("amd64", "arm64"):
        contents = (REPO_ROOT / f"docker/Dockerfile.{arch}").read_text()
        assert "--symlink-install" in contents
        for source, target in (
            ("cyclo_brain/policy", "/opt/cyclo/policy"),
            ("cyclo_brain/sdk", "/opt/cyclo/sdk"),
            ("shared/shared/robot_configs", "/orchestrator_config"),
            ("docker/supervisor_api", "/opt/supervisor_api"),
            ("docker", "/opt/cyclo/docker"),
        ):
            assert f"ln -s {root}/{source} {target}" in contents
        assert f"COPY cyclo_brain/policy/common {root}/cyclo_brain/policy/common" in contents
        assert f"COPY docker/supervisor_api {root}/docker/supervisor_api" in contents
        assert "COPY cyclo_brain/policy/common /opt/cyclo" not in contents
        # Standalone images retain assets; Compose overlays them directly so
        # nginx does not need traversal permission on /root.
        for name in ("urdf", "ffw_description", "open_manipulator_description"):
            assert (
                f"COPY shared/shared/robot_configs/{name}/ /usr/share/nginx/html/urdf/{name}/"
            ) in contents


def test_interactive_bashrc_includes_simple_ros_zenoh_block():
    dockerfiles = (
        REPO_ROOT / "docker" / "Dockerfile.arm64",
        REPO_ROOT / "docker" / "Dockerfile.amd64",
        REPO_ROOT / "cyclo_brain" / "policy" / "lerobot" / "Dockerfile.arm64",
        REPO_ROOT / "cyclo_brain" / "policy" / "lerobot" / "Dockerfile.amd64",
        REPO_ROOT / "cyclo_brain" / "policy" / "groot" / "Dockerfile.arm64",
        REPO_ROOT / "cyclo_brain" / "policy" / "groot" / "Dockerfile.amd64",
        REPO_ROOT / "cyclo_brain" / "policy" / "abot" / "Dockerfile.amd64",
        REPO_ROOT / "cyclo_brain" / "policy" / "lingbot_vla" / "Dockerfile.amd64",
        REPO_ROOT / "cyclo_brain" / "policy" / "rldx" / "Dockerfile.amd64",
    )
    required = (
        "export ROS_DOMAIN_ID=30",
        "export RMW_IMPLEMENTATION=rmw_zenoh_cpp",
        "export ZENOH_CONFIG_OVERRIDE='transport/shared_memory/enabled=true'",
        "# export ZENOH_CONFIG_OVERRIDE='transport/shared_memory/enabled=true;mode=\\\"client\\\";connect/endpoints=[\\\"tcp/192.168.60.139:7447\\\"]'",
    )
    removed = (
        "export ZENOH_ROUTER_IP=${ZENOH_ROUTER_IP:-127.0.0.1}",
        "export ZENOH_ROUTER_PORT=${ZENOH_ROUTER_PORT:-7447}",
        "if [ \"${ZENOH_ROUTER_IP}\" = \"127.0.0.1\" ]",
        "export ZENOH_TRANSPORT_SHM_ENABLED=${ZENOH_TRANSPORT_SHM_ENABLED:-true}",
        "export ZENOH_SHM_ENABLED=${ZENOH_SHM_ENABLED:-true}",
    )

    for dockerfile in dockerfiles:
        contents = dockerfile.read_text()
        for expected in required:
            assert expected in contents, f"{dockerfile} is missing {expected}"
        for unexpected in removed:
            assert unexpected not in contents, f"{dockerfile} still has {unexpected}"


def test_dockerfiles_prepend_ros_zenoh_block_before_existing_bashrc():
    dockerfiles = (
        REPO_ROOT / "docker" / "Dockerfile.arm64",
        REPO_ROOT / "docker" / "Dockerfile.amd64",
        REPO_ROOT / "cyclo_brain" / "policy" / "lerobot" / "Dockerfile.arm64",
        REPO_ROOT / "cyclo_brain" / "policy" / "lerobot" / "Dockerfile.amd64",
        REPO_ROOT / "cyclo_brain" / "policy" / "groot" / "Dockerfile.arm64",
        REPO_ROOT / "cyclo_brain" / "policy" / "groot" / "Dockerfile.amd64",
        REPO_ROOT / "cyclo_brain" / "policy" / "abot" / "Dockerfile.amd64",
        REPO_ROOT / "cyclo_brain" / "policy" / "lingbot_vla" / "Dockerfile.amd64",
        REPO_ROOT / "cyclo_brain" / "policy" / "rldx" / "Dockerfile.amd64",
    )

    for dockerfile in dockerfiles:
        contents = dockerfile.read_text()
        write_block_index = contents.index("> /tmp/cyclo_bashrc")
        existing_bashrc_index = contents.index("cat /root/.bashrc >> /tmp/cyclo_bashrc")
        assert write_block_index < existing_bashrc_index, (
            f"{dockerfile} must write Cyclo env before appending the base bashrc"
        )


def test_new_worker_bashrc_defaults_and_remote_override(tmp_path):
    for backend in ("abot", "lingbot_vla", "rldx"):
        contents = (REPO_ROOT / f"cyclo_brain/policy/{backend}/Dockerfile.amd64").read_text()
        start = contents.index("RUN {")
        end = contents.index("mv /tmp/cyclo_bashrc /root/.bashrc", start)
        block = contents[start + 4:end + len("mv /tmp/cyclo_bashrc /root/.bashrc")]
        bashrc = tmp_path / f"{backend}.bashrc"
        staging = tmp_path / f"{backend}.staging"
        bashrc.write_text('[ -z "$PS1" ] && return\n')
        block = block.replace("/tmp/cyclo_bashrc", str(staging)).replace("/root/.bashrc", str(bashrc))
        subprocess.run(["sh", "-c", block], check=True, capture_output=True)
        command = 'printf "%s\\n" "$ROS_DOMAIN_ID" "$RMW_IMPLEMENTATION" "$ZENOH_CONFIG_OVERRIDE"'
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("ROS_", "RMW_", "ZENOH_"))}

        def read_environment():
            return subprocess.run(
                ["bash", "--noprofile", "--rcfile", str(bashrc), "-ic", command],
                env=env, check=True, capture_output=True, text=True,
            ).stdout.splitlines()

        assert read_environment() == [
            "30", "rmw_zenoh_cpp", "transport/shared_memory/enabled=true",
        ]
        remote = 'transport/shared_memory/enabled=true;mode="client";connect/endpoints=["tcp/192.0.2.1:7447"]'
        bashrc.write_text(bashrc.read_text().replace(
            "export ZENOH_CONFIG_OVERRIDE='transport/shared_memory/enabled=true'",
            f"export ZENOH_CONFIG_OVERRIDE='{remote}'",
        ))
        assert read_environment() == ["30", "rmw_zenoh_cpp", remote]


def test_ros_zenoh_runtime_env_file_is_not_referenced_by_images_or_s6():
    paths = (
        REPO_ROOT / "docker" / "Dockerfile.arm64",
        REPO_ROOT / "docker" / "Dockerfile.amd64",
        REPO_ROOT / "cyclo_brain" / "policy" / "lerobot" / "Dockerfile.arm64",
        REPO_ROOT / "cyclo_brain" / "policy" / "lerobot" / "Dockerfile.amd64",
        REPO_ROOT / "cyclo_brain" / "policy" / "groot" / "Dockerfile.arm64",
        REPO_ROOT / "cyclo_brain" / "policy" / "groot" / "Dockerfile.amd64",
        REPO_ROOT / "docker" / "s6-services" / "common" / "ros2_service_run.sh",
        REPO_ROOT / "cyclo_brain" / "policy" / "common" / "s6-services" / "engine-process" / "run",
    )

    for path in paths:
        contents = path.read_text()
        assert "CYCLO_ROS_ENV_FILE" not in contents, f"{path} references the old env file hook"
        assert "ros_zenoh.env" not in contents, f"{path} references the old runtime env file"


def test_policy_runtime_is_launch_managed_not_an_independent_s6_service():
    services = REPO_ROOT / "docker/s6-services"
    assert not (services / "policy-runtime").exists()
    assert not (services / "user/contents.d/policy-runtime").exists()
    compose = (REPO_ROOT / "docker/docker-compose.yml").read_text()
    assert "/run/service/policy-runtime" not in compose
    assert "stop_grace_period: 80s" in compose
    for arch in ("amd64", "arm64"):
        assert "s6-rc.d/policy-runtime" not in (REPO_ROOT / f"docker/Dockerfile.{arch}").read_text()


def test_ros_services_allow_their_finish_script_to_complete():
    root = REPO_ROOT / "docker/s6-services"
    for name in ("cyclo_intelligence", "orchestrator", "cyclo_data", "bt_node"):
        service = root / name
        if name == "cyclo_data":
            # ros2 run waits for its child after SIGINT; retain default SIGTERM.
            assert not (service / "down-signal").exists()
        else:
            assert int((service / "down-signal").read_text()) == 2
        assert int((service / "timeout-finish").read_text()) == 35000
    # Runtime launch may need 40 s, then its group cleanup up to 30 s. The
    # container must not truncate either phase with the old 45 s grace period.
    assert int((root / "cyclo_intelligence/timeout-kill").read_text()) == 40000
    assert "TIMEOUT=30" in (root / "common/ros2_service_finish.sh").read_text()


def test_s6_services_run_through_interactive_bashrc_shell():
    paths = (
        REPO_ROOT / "docker" / "s6-services" / "common" / "ros2_service_run.sh",
        REPO_ROOT / "cyclo_brain" / "policy" / "common" / "s6-services" / "engine-process" / "run",
    )

    for path in paths:
        contents = path.read_text()
        assert "bash -ic" in contents, f"{path} does not run through an interactive bashrc shell"
        assert "source /root/.bashrc" not in contents, f"{path} manually sources /root/.bashrc"
        assert "export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-30}" in contents
        assert (
            "export ZENOH_CONFIG_OVERRIDE=${ZENOH_CONFIG_OVERRIDE:-transport/shared_memory/enabled=true}"
            in contents
        )
        assert "export ZENOH_ROUTER_IP=${ZENOH_ROUTER_IP:-127.0.0.1}" not in contents


def test_compose_does_not_override_ros_zenoh_runtime_env():
    contents = (REPO_ROOT / "docker" / "docker-compose.yml").read_text()

    removed_entries = (
        "ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-30}",
        "RMW_IMPLEMENTATION=rmw_zenoh_cpp",
        "CYCLO_ROS_ENV_FILE=",
        "ZENOH_ROUTER_IP=127.0.0.1",
        "ZENOH_ROUTER_PORT=7447",
        "ZENOH_CONFIG_OVERRIDE=transport/shared_memory/enabled=true",
        "ZENOH_TRANSPORT_SHM_ENABLED=true",
        "ZENOH_SHM_ENABLED=true",
    )
    for entry in removed_entries:
        assert entry not in contents


def test_cyclo_runtime_ports_avoid_physical_ai_defaults():
    compose = (REPO_ROOT / "docker" / "docker-compose.yml").read_text()
    nginx_run = (REPO_ROOT / "docker" / "s6-services" / "nginx" / "run").read_text()
    supervisor_run = (
        REPO_ROOT / "docker" / "s6-services" / "supervisor_api" / "run"
    ).read_text()
    launch = (
        REPO_ROOT / "orchestrator" / "launch" / "orchestrator_bringup.launch.py"
    ).read_text()
    orchestrator = (
        REPO_ROOT / "orchestrator" / "orchestrator" / "orchestrator_node.py"
    ).read_text()
    ui_config = (
        REPO_ROOT / "orchestrator" / "ui" / "public" / "cyclo-config.js"
    ).read_text()

    expected_defaults = (
        "CYCLO_UI_PORT=${CYCLO_UI_PORT:-7080}",
        "CYCLO_ROSBRIDGE_PORT=${CYCLO_ROSBRIDGE_PORT:-7090}",
        "CYCLO_VIDEO_SERVER_PORT=${CYCLO_VIDEO_SERVER_PORT:-7082}",
        "CYCLO_WEB_VIDEO_SERVER_PORT=${CYCLO_WEB_VIDEO_SERVER_PORT:-7085}",
        "CYCLO_SUPERVISOR_API_PORT=${CYCLO_SUPERVISOR_API_PORT:-7100}",
    )
    for expected in expected_defaults:
        assert expected in compose

    assert 'UI_PORT="$(port_or_default ' in nginx_run
    assert "CYCLO_UI_PORT:-}\" 7080" in nginx_run
    assert "CYCLO_ROSBRIDGE_PORT:-}\" 7090" in nginx_run
    assert "CYCLO_VIDEO_SERVER_PORT:-}\" 7082" in nginx_run
    assert "CYCLO_WEB_VIDEO_SERVER_PORT:-}\" 7085" in nginx_run
    assert "CYCLO_SUPERVISOR_API_PORT:-}\" 7100" in nginx_run
    assert 'PORT="${CYCLO_SUPERVISOR_API_PORT:-7100}"' in supervisor_run
    assert "_env_int('CYCLO_ROSBRIDGE_PORT', '7090')" in launch
    assert "_env_int('CYCLO_WEB_VIDEO_SERVER_PORT', '7085')" in launch
    assert "_env_int('CYCLO_VIDEO_SERVER_PORT', '7082')" in orchestrator
    assert "uiPort: 7080" in ui_config
    assert "rosbridgePort: 7090" in ui_config
    assert "videoServerPort: 7082" in ui_config
    assert "webVideoServerPort" not in ui_config
    assert "supervisorApiPort: 7100" in ui_config

    for old_default in (
        "CYCLO_UI_PORT=${CYCLO_UI_PORT:-80}",
        "CYCLO_ROSBRIDGE_PORT=${CYCLO_ROSBRIDGE_PORT:-9090}",
        "CYCLO_VIDEO_SERVER_PORT=${CYCLO_VIDEO_SERVER_PORT:-8082}",
        "CYCLO_WEB_VIDEO_SERVER_PORT=${CYCLO_WEB_VIDEO_SERVER_PORT:-8085}",
        "CYCLO_SUPERVISOR_API_PORT=${CYCLO_SUPERVISOR_API_PORT:-8100}",
    ):
        assert old_default not in compose


def test_nginx_runtime_port_rewrite_keeps_data_api_on_video_server():
    nginx_run = (REPO_ROOT / "docker" / "s6-services" / "nginx" / "run").read_text()
    nginx_conf = (REPO_ROOT / "orchestrator" / "ui" / "nginx.conf").read_text()

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        conf_path = tmp_path / "default.conf"
        config_path = tmp_path / "cyclo-config.js"
        script_path = tmp_path / "run-nginx-test.sh"

        conf_path.write_text(nginx_conf)
        test_script = nginx_run.split('exec nginx -g "daemon off;"')[0]
        test_script = test_script.replace(
            "/etc/nginx/conf.d/default.conf",
            str(conf_path),
        )
        test_script = test_script.replace(
            "/usr/share/nginx/html/cyclo-config.js",
            str(config_path),
        )
        script_path.write_text(test_script)

        subprocess.run(
            ["bash", str(script_path)],
            check=True,
            text=True,
            capture_output=True,
            env={
                **os.environ,
                "CYCLO_UI_PORT": "7080",
                "CYCLO_ROSBRIDGE_PORT": "7090",
                "CYCLO_VIDEO_SERVER_PORT": "7082",
                "CYCLO_WEB_VIDEO_SERVER_PORT": "17885",
                "CYCLO_SUPERVISOR_API_PORT": "7100",
            },
        )

        rewritten = conf_path.read_text()
        assert "listen 7080;" in rewritten
        assert "location = /webrtc/offer" in rewritten
        assert "proxy_pass http://127.0.0.1:17885/offer;" in rewritten
        signaling = rewritten.split("location = /webrtc/offer", 1)[1].split("}", 1)[0]
        assert "proxy_set_header Host $http_host;" in signaling
        assert "proxy_set_header X-Real-IP $remote_addr;" in signaling
        assert "proxy_http_version 1.1;" in signaling
        assert "proxy_set_header Upgrade $http_upgrade;" in signaling
        assert 'proxy_set_header Connection "upgrade";' in signaling
        assert "location /api/" in rewritten
        assert "proxy_pass http://127.0.0.1:7100/;" in rewritten
        assert "location /data-api/" in rewritten
        assert "proxy_pass http://127.0.0.1:7082/;" in rewritten
        assert rewritten.count("proxy_pass http://127.0.0.1:7100/;") == 1
        assert rewritten.count("proxy_pass http://127.0.0.1:7082/;") == 1

        runtime_config = config_path.read_text()
        assert "rosbridgePort: 7090" in runtime_config
        assert "videoServerPort: 7082" in runtime_config


def test_policy_compose_keeps_image_defaults_in_images():
    compose = (REPO_ROOT / "docker" / "docker-compose.yml").read_text()
    duplicated_entries = (
        "ZENOH_SDK_PATH=/zenoh_sdk",
        "ROBOT_CLIENT_SDK_PATH=/robot_client_sdk",
        "ACTION_CHUNK_PROCESSING_SDK_PATH=/action_chunk_processing_sdk",
        "POLICY_BACKEND=lerobot",
        "POLICY_ENGINE_MODULE=lerobot_engine",
        "POLICY_BACKEND=groot",
        "POLICY_ENGINE_MODULE=groot_engine",
        "GROOT_TRT_ENABLED=false",
        "CONTROL_HZ=100",
        "INFERENCE_HZ=15",
        "TARGET_CHUNK_SIZE=none",
        "REFILL_MARGIN_S=0.2",
        "REFILL_LATENCY_WARMUP_SAMPLES=1",
        "REFILL_LATENCY_SAMPLE_MAX_S=2.0",
        "HF_HOME=/root/.cache/huggingface",
        "HUGGINGFACE_HUB_CACHE=/root/.cache/huggingface/hub",
        "TRANSFORMERS_CACHE=/root/.cache/huggingface/hub",
    )
    for entry in duplicated_entries:
        assert entry not in compose

    policy_dockerfiles = (
        REPO_ROOT / "cyclo_brain" / "policy" / "lerobot" / "Dockerfile.arm64",
        REPO_ROOT / "cyclo_brain" / "policy" / "lerobot" / "Dockerfile.amd64",
        REPO_ROOT / "cyclo_brain" / "policy" / "groot" / "Dockerfile.arm64",
        REPO_ROOT / "cyclo_brain" / "policy" / "groot" / "Dockerfile.amd64",
    )
    for dockerfile in policy_dockerfiles:
        contents = dockerfile.read_text()
        assert "ENV ROBOT_CLIENT_SDK_PATH=/robot_client_sdk" in contents
        assert "ACTION_CHUNK_PROCESSING_SDK_PATH" not in contents


def test_policy_images_override_inherited_huggingface_cache_paths():
    services = yaml.safe_load((REPO_ROOT / "docker/docker-compose.yml").read_text())["services"]
    for runtime in ("lerobot", "groot"):
        assert "./huggingface:/root/.cache/huggingface" in services[runtime]["volumes"]
        for arch in ("amd64", "arm64"):
            path = REPO_ROOT / f"cyclo_brain/policy/{runtime}/Dockerfile.{arch}"
            contents = path.read_text()
            assert "ENV HF_HOME=/root/.cache/huggingface" in contents
            for name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "TRANSFORMERS_CACHE"):
                assert f"ENV {name}=/root/.cache/huggingface/hub" in contents, (
                    f"{path}: inherited {name} can bypass the persistent Compose cache"
                )


def test_core_and_inference_workers_install_the_same_zenoh_wheel():
    requirements = "cyclo_brain/sdk/requirements-zenoh.txt"
    lines = (REPO_ROOT / requirements).read_text().splitlines()
    wheel, = (line for line in lines if line.startswith("zenoh-ros2-sdk @ "))
    url, digest = wheel.split("#sha256=")
    assert url.endswith("-py3-none-any.whl")
    assert len(bytes.fromhex(digest)) == 32
    # The Jazzy 0.2.13 vendor ships Zenoh C 1.10.1. Mismatched shared
    # memory payloads can fail to deserialize after successful discovery.
    transport = "eclipse-zenoh==1.10.1"
    assert transport in lines
    abot = REPO_ROOT / "cyclo_brain/policy/abot/requirements-inference.txt"
    assert transport in abot.read_text().splitlines()
    for arch in ("amd64", "arm64"):
        core = (REPO_ROOT / f"docker/Dockerfile.{arch}").read_text()
        for package in ("rmw-zenoh-cpp", "zenoh-cpp-vendor"):
            assert f"ros-${{ROS_DISTRO}}-{package}=0.2.13-*" in core, arch
    assert "rosbags>=0.11.0" in lines

    images = [*REPO_ROOT.glob("docker/Dockerfile.*64"),
              *REPO_ROOT.glob("cyclo_brain/policy/*/Dockerfile.*64")]
    for image in images:
        contents = image.read_text()
        assert f"COPY {requirements} /opt/requirements-zenoh.txt" in contents, image
        assert "-r /opt/requirements-zenoh.txt" in contents, image
        assert "/zenoh_sdk" not in contents and "sdk/zenoh_ros2_sdk" not in contents, image
    compose = (REPO_ROOT / "docker/docker-compose.yml").read_text()
    assert ":/zenoh_sdk:" not in compose
    assert "sdk/zenoh_ros2_sdk" not in (REPO_ROOT / ".gitmodules").read_text()


def test_lerobot_images_use_the_shared_inference_dependency_profile():
    dockerfiles = (
        REPO_ROOT / "cyclo_brain" / "policy" / "lerobot" / "Dockerfile.arm64",
        REPO_ROOT / "cyclo_brain" / "policy" / "lerobot" / "Dockerfile.amd64",
    )

    for dockerfile in dockerfiles:
        contents = dockerfile.read_text()
        assert "COPY cyclo_brain/policy/lerobot/dependency_profile/ /opt/cyclo-lerobot-profile/" in contents
        assert contents.count("install.py --profile inference --project /lerobot --manager ") == 1
        manager = "uv" if dockerfile.name.endswith("amd64") else "pip"
        assert f"--manager {manager}" in contents
        assert '--expected-profile-sha256 "$CYCLO_PROFILE_SHA256"' in contents
        assert '--expected-lock-sha256 "$LEROBOT_LOCK_SHA256"' in contents
        assert not any('".[' in line and "pip install" in line for line in contents.splitlines())


def test_policy_build_contexts_use_runtime_specific_ignore_files():
    compose = (REPO_ROOT / "docker" / "docker-compose.yml").read_text()
    assert compose.count("context: ..") == 6

    main_ignores = []
    policy_root = REPO_ROOT / "cyclo_brain" / "policy"
    for arch in ("amd64", "arm64"):
        main_ignore = (
            REPO_ROOT / "docker" / f"Dockerfile.{arch}.dockerignore"
        ).read_text()
        lerobot_ignore = (
            policy_root / "lerobot" / f"Dockerfile.{arch}.dockerignore"
        ).read_text()
        groot_ignore = (
            policy_root / "groot" / f"Dockerfile.{arch}.dockerignore"
        ).read_text()

        assert not any(line.startswith("!") for line in lerobot_ignore.splitlines())
        assert "docker/" in lerobot_ignore
        assert "cyclo_brain/policy/groot/" in lerobot_ignore
        assert "cyclo_brain/policy/lerobot/" not in lerobot_ignore
        assert not any(line.startswith("!") for line in groot_ignore.splitlines())
        assert "docker/" in groot_ignore
        assert "cyclo_brain/policy/lerobot/" in groot_ignore
        assert "cyclo_brain/policy/groot/" not in groot_ignore.splitlines()

        main_ignores.append(main_ignore)
        for required in (
            "!orchestrator/**",
            "!cyclo_data/**",
            "!interfaces/**",
            "!shared/**",
            "!cyclo_brain/policy/common/**",
            "!cyclo_brain/sdk/requirements-zenoh.txt",
            "!cyclo_brain/sdk/robot_client/**",
            "!cyclo_brain/sdk/action_chunk_processing/**",
            "!docker/s6-services/**",
            "!docker/supervisor_api/**",
        ):
            assert required in main_ignore
        assert "!docker/**" not in main_ignore
        assert "!cyclo_brain/policy/lerobot/lerobot/**" not in main_ignore
        assert "!cyclo_brain/policy/groot/Isaac-GR00T/**" not in main_ignore

    assert main_ignores[0] == main_ignores[1]


def test_inference_build_contexts_exclude_optional_benchmark_sources():
    policy_root = REPO_ROOT / "cyclo_brain/policy"
    for runtime, upstream, arches in (
        ("groot", "Isaac-GR00T", ("amd64", "arm64")),
        ("rldx", "RLDX-1", ("amd64",)),
    ):
        for arch in arches:
            rules = (policy_root / runtime / f"Dockerfile.{arch}.dockerignore").read_text().splitlines()
            assert f"cyclo_brain/policy/{runtime}/{upstream}/external_dependencies/" in rules
            assert f"cyclo_brain/policy/{runtime}/{upstream}/" not in rules
            assert not any(rule.startswith("!") for rule in rules)


def test_policy_workers_install_only_the_shared_engine_service():
    policy_root = REPO_ROOT / "cyclo_brain" / "policy"
    assert not (policy_root / "common" / "s6-services" / "main-runtime").exists()
    assert not (policy_root / "groot" / "s6-services").exists()

    for backend in ("lerobot", "groot"):
        for arch in ("amd64", "arm64"):
            contents = (policy_root / backend / f"Dockerfile.{arch}").read_text()
            assert (
                "COPY cyclo_brain/policy/common/s6-services/ "
                "/etc/s6-overlay/s6-rc.d/"
            ) in contents
            assert "rm -rf /etc/s6-overlay/s6-rc.d/main-runtime" in contents
            assert "rm -f /etc/s6-overlay/s6-rc.d/user/contents.d/main-runtime" in contents
            assert (
                "COPY cyclo_brain/policy/common/catalog/ /policy_runtime/catalog/"
            ) in contents


def test_groot_amd64_keeps_numpy_compatible_with_opencv():
    dockerfile = (
        REPO_ROOT / "cyclo_brain" / "policy" / "groot" / "Dockerfile.amd64"
    )
    contents = dockerfile.read_text()

    assert contents.count('"numpy==1.26.4"') >= 3
    assert contents.count('"ml_dtypes==0.5.4"') >= 2
