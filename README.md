# BM1688 语音告警查询

## 部署

```sh
# 已配置好 ALSA 的板卡直接升级，沿用已部署的模型、运行库和设备配置
cd /data/voice-service && sudo sh ./dist/edge-voice-bm1688-0.1.15.run
```

```sh
# 首次部署时，把已有的 0.1.3.run 放到 /data/voice-service/dist/ 提取权重
cd /data/voice-service && if [ ! -d /data/edge-agent/voice-deploy/models ]; then
  sudo sh ./extract-bm1688-models.sh ./dist/edge-voice-bm1688-0.1.3.run
fi
```

```sh
# WAV 模式，无麦克风和扬声器时使用
cd /data/voice-service && sudo sh ./dist/edge-voice-bm1688-0.1.15.run --input wav \
  --runtime ./dist/edge-voice-runtime-cpython310-v1.tar.gz
```

```sh
# 麦克风模式，接好硬件后执行
# 麦克风参考 E:\service_micphone，扬声器参考 E:\audioplayer
# 复用板端已有的 arecord 和 aplay，无需额外安装 ALSA
(
  set -e
  cd /data/voice-service
  arecord -l
  aplay -l
  printf '输入麦克风卡号,设备号，例如 0,0：'
  read -r capture_device
  printf '输入扬声器卡号,设备号，以 aplay -l 为准，例如 1,0：'
  read -r playback_device
  test -n "$capture_device" && test -n "$playback_device" || exit 1
  # 将卡号,设备号转为 ALSA PCM 名称，已带前缀的名称直接使用
  case "$capture_device" in *:*) ;; *,*) capture_device="plughw:$capture_device" ;; esac
  case "$playback_device" in *:*) ;; *,*) playback_device="plughw:$playback_device" ;; esac
  sudo sh ./dist/edge-voice-bm1688-0.1.15.run --input alsa \
    --capture-device "$capture_device" --playback-device "$playback_device" \
    --runtime ./dist/edge-voice-runtime-cpython310-v1.tar.gz
)
```

## 查看日志

```sh
# 实时查看运行日志
sudo tail -F /data/edge-agent/voice-deploy/log/edge-voice.log
```

```sh
# 查看服务启动报错
sudo journalctl -u edge-voice.service -b -n 50 --no-pager
```

## 修改配置

```sh
# conversation.listen_timeout_seconds 控制唤醒后和播完后等待开口的秒数，默认 8 秒
# 等待超时后回到待唤醒
# ALSA 模式在等待和录制提问时持续检测唤醒词，再次唤醒会清空当前录音并重新计时
# 播报期间暂停采集，播完后继续监听
# models.kws 配置唤醒词和阈值
vim /data/edge-agent/voice-deploy/edge-voice-bm1688/config.yaml
sudo systemctl restart edge-voice.service
```
