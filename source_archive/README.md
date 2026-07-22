# 课程数据包放置说明

本目录用于放置课程提供的 `MMR.zip`。为了让两项实践按默认命令运行，请保持文件路径为：

```text
SmartMedicine_MMR_Chapter11/source_archive/MMR.zip
```

当前本地课程包信息：

- 文件大小：354,004,532 字节
- SHA-256：`4AA14BBFB639EE24DD4A196085165FB3E71D441ADB0569E93A662B0A34E9BE64`

该压缩包超过普通 GitHub 单文件限制，根目录 `.gitignore` 已将其排除。请根据课程授权方式获取数据，不要公开上传无再分发许可的材料。方法背景请引用 Guo、Zhang 和 Bing（2017），DOI：`10.3892/mmr.2017.7608`。

放置完成后，可分别运行：

```powershell
cd 01_Basic_Practice
python scripts\run_all.py --zip ..\source_archive\MMR.zip

cd ..\02_Advanced_Practice
python scripts\run_all.py --zip ..\source_archive\MMR.zip
```
