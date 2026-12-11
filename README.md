# BM1688 语音告警查询

## 部署

```sh
# 已配置好 ALSA 的板卡直接升级，后续覆盖同名安装包即可
# 服务启动后，模型加载和麦克风检查通过时会播报「准备完成」
# 听到「我在」后再提问。MeloTTS 和 CuteTTS 各播放自己的预生成 WAV
# CuteTTS 配置自定义音色时，「我在」由该音色合成并缓存
# 麦克风、KWS、ASR、AEC、扬声器和回复 WAV 统一使用 16 kHz
# 两种 TTS 按模型的原生采样率合成，再转换为 16 kHz 输出
# 播报时说唤醒词可以打断。默认用播放 PCM 作为 Athena 回声消除的参考
cd /data/voice-service && sudo sh ./dist/edge-voice-bm1688.run
```

```sh
# 首次部署时提取模型包。文件可以改名，把引号内路径换成实际文件名
cd /data/voice-service && if [ ! -d /data/edge-agent/voice-deploy/models ]; then
  sudo sh ./extract-bm1688-models.sh './dist/edge-voice-models.tar.gz'
fi
```

```sh
# WAV 模式，无麦克风和扬声器时使用
cd /data/voice-service && sudo sh ./dist/edge-voice-bm1688.run --input wav \
  --runtime ./dist/edge-voice-runtime.tar.gz
```

```sh
# 麦克风模式，接好硬件后执行
# 麦克风用 arecord，扬声器通过本机 PortAudio 以 16 kHz 打开，录放使用相同采样率
# 安装包内置 ARM64 PortAudio，使用板端已有的 libasound.so.2
(
  set -e
  cd /data/voice-service
  arecord -l
  printf '输入麦克风卡号,设备号，例如 0,0：'
  read -r capture_device
  printf '输入扬声器卡号,设备号，如 1,0，留空使用默认设备：'
  read -r playback_device
  test -n "$capture_device" || exit 1
  case "$capture_device" in *:*) ;; *,*) capture_device="plughw:$capture_device" ;; esac
  sudo sh ./dist/edge-voice-bm1688.run --input alsa \
    --capture-device "$capture_device" --playback-device "${playback_device:-default}" \
    --runtime ./dist/edge-voice-runtime.tar.gz
)
```

## 查看日志

```sh
# 实时查看运行日志
# 服务启动时和运行期间每小时清理一次，文件日志最多保留 7 天，并继续按大小轮转
# [ASR] 识别结果 显示 X-ASR 实际识别出的文字
sudo tail -F /data/edge-agent/voice-deploy/log/edge-voice.log
```

```sh
# 查看服务启动报错
sudo journalctl -u edge-voice.service -b -n 50 --no-pager
```

## 管理页面

```sh
# 麦克风模式管理页默认监听 0.0.0.0:8765，从同网段浏览器打开 http://10.124.116.227:8765
# 板卡 IP 变化时，把上面的 IP 换成板卡实际地址
# 在页面保存设置后，服务会自动重启并应用配置
# 运行日志可按 KWS、ASR、TTS 等模块筛选
# 「对话记录」显示最近识别的问题和生成的回答，随服务日志保留和轮转
# 默认使用 MeloTTS，由 edge-voice.service 在 BM1688 本地推理
# 切换引擎并保存后，新引擎会合成重启时的「准备完成」
```

## 修改配置

```sh
# conversation.listen_timeout_seconds 控制「我在」或答复播完后等待开口的秒数，默认 8 秒
# 等待超时后回到待唤醒
# ALSA 模式在等待和录制提问时持续检测唤醒词，再次唤醒会清空当前录音并重新计时
# playback.volume 是扬声器播放音量，默认 0.4（40%），也可在页面调整并保存
# playback.device 可填 default、PortAudio 输出设备名称、1,0 或 hw:1,0；旧 plughw: 名称按 hw: 匹配
# web_host 和 web_port 设置管理页监听地址和端口，默认 0.0.0.0 和 8765
# playback.echo_cancellation.enabled 控制播报期间的回声消除和打断，默认 true
# reference 默认 playback，按 PortAudio 的 DAC 时间对齐播放参考。可用 reference_delay_ms 调整额外延时
# 声卡有同步参考输入时，可设 reference: capture、capture.channels: 2、reference_channel: 1
# capture.mic_channel: 0 表示第一路麦克风，reference_channel: 1 表示第二路参考
# models.kws 配置唤醒词和阈值
# 例如在 models.kws 设置 wake_word: 你好小信 和 token_thresholds: {你好小信: {信: 0.05}}
# 旧 suffix_thresholds 仍有效。两处都设置同一个字时，用 token_thresholds 的数值
# models.tts.voice_path 可填 CuteTTS 的 .npz 音色配置或 .wav 参考音频，留空使用默认音色
# models.tts.melotts_bmodel 指向模型包里的 BM1688 权重，MeloTTS 文本前处理随程序安装包部署
vim /data/edge-agent/voice-deploy/edge-voice-bm1688/config.yaml
sudo systemctl restart edge-voice.service
```

## PortAudio 构建输入

- [PortAudio v19.7.0 源码](https://codeload.github.com/PortAudio/portaudio/tar.gz/refs/tags/v19.7.0) SHA-256 `5af29ba58bbdbb7bbcefaeacc77ec8fc413f0db6f4c4e286c40c3e1b83174fa0`
- [Ubuntu 22.04 ARM64 ALSA 开发头文件](https://ports.ubuntu.com/ubuntu-ports/pool/main/a/alsa-lib/libasound2-dev_1.2.6.1-1ubuntu1_arm64.deb) SHA-256 `60a1144510d7a4b99d647eb9f9852519e89b69692fb377be580c241a247b11e2`
- 将源码和头文件的解包路径分别传给 `build_bm1688.py --portaudio-dir` 和 `--alsa-headers`。打包时用 `package_bm1688.py --portaudio` 和 `--portaudio-license` 指定生成的共享库与源码中的 `LICENSE.txt`。

## 完全卸载

```sh
# 停止服务并取消开机启动，再删除程序、配置、模型、运行库和服务日志文件
(
  set -e
  cd /
  if [ -e /etc/systemd/system/edge-voice.service ] || [ -L /etc/systemd/system/edge-voice.service ]; then
    sudo systemctl disable --now edge-voice.service
  fi
  sudo rm -f -- /etc/systemd/system/edge-voice.service
  sudo systemctl daemon-reload
  sudo rm -rf -- /data/edge-agent/voice-deploy
)

# 如需同时删除手动上传的项目、安装包和测试音频，确认无需保留后再执行
# sudo rm -rf -- /data/voice-service
```
