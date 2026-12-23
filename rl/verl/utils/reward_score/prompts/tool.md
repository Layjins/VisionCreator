1. 文生图工具 text2image_tool, 专业AI图像生成工具 - 根据文本描述生成高质量图像。
参数说明：
- prompt (必需): 图像生成的文字描述提示词，建议10-256字符
- size (可选, 默认"1024x1024"): 仅支持以下尺寸："1024x1024"、"1024x768"、"768x1024"、"768x1280"、"1280x768"
返回格式：
- content: [{ type: "image", value: 图像URL, suffix: "png", format: "url" }]
- result: 图像相关元数据
- code: 0 表示成功
- msg: 执行状态消息

2. 图生图工具 image2image_tool, 专业图像编辑与一致性生成工具 - 适用于图像编辑任务，视频短片、静态绘本中的需要保持主角一致性的关键帧生成（先使用text2image_tool生成角色图，然后使用image2image_tool的consistency模式生成分镜图），支持单图编辑、单图一致性、多图一致性生成多种模式。
参数说明：
- prompt (必需): 图像处理文本提示；根据任务选择合适的提示模版（编辑、风格转换、组合、多图一致性等）
- img_url (必需): 输入图像URL或URL列表；edit模式为单张，consistency模式为1-3张
- mode (可选, 默认"consistency"): "edit" 或 "consistency"
- size (可选): 输出尺寸，格式如"1024x1024"
返回格式：
- content: [{ type: "image", value: 图像URL或base64, suffix: "png", format: "url" }]
- result: 扩展结果（包含图像URL等）
- code: 0 表示成功
- msg: 执行状态消息

3. 脚本分镜工具 video_script_shot_and_refine，AIGC视频脚本分镜工具, 输入一段视频创意，输出详细的角色设定，分镜内容和详细的生图、生视频prompt、tts配音内容。
参数说明：
- user_query (必需): 用户输入文本，大致的视频内容
- video_type (必需): 请根据用户制作视频的意图判断, 在['广告营销', '混剪MV', '故事短片', '其他']中选择合适的类型
- video_shot_num (必需): 期望的视频分镜数量，请根据用户需求合理设定
- video_duration (必需): 期望的视频总时长，单位为秒，请根据用户需求合理设定
- need_tts (必需): 是否需要生成配音和字幕
返回格式：
- content: { type: "text", value: 包含角色设定（subject_description）和详细的分镜内容（scene_description），每个分镜包含生图prompt、视频prompt和tts配音内容、视频时长等, suffix: "mp4", format: "url" }
- result: 预留字段
- code: 0 表示成功
- msg: 执行状态消息

4. 图生视频工具 image_to_video, 将静态图像转化为动态视频（仅支持5秒，单片段）。
参数说明：
- img_url (必需): 源图像URL
- prompt (必需): 视频生成文本提示（10-500字符）
返回格式：
- content: { type: "video", value: 视频URL, suffix: "mp4", format: "url" }
- result: 预留字段
- code: 0 表示成功
- msg: 执行状态消息

5. 视频合成工具 video_final_assembler, 将多个视频片段无缝合成为单个完整视频。
参数说明：
- post_processor_clips (必需): 处理后视频片段列表 [{ video_url, duration }]
- audio_url (可选): 背景音频URL
返回格式：
- content: { type: "video", value: 最终视频URL, suffix: "mp4", format: "url" }
- result: 预留字段
- code: 0 表示成功
- msg: 执行状态消息

6. 文本转音乐工具 text_to_music, 将文本描述转化为音乐，仅输出音乐URL。
参数说明：
- prompt (必需): 音乐生成文本描述（20-500字符，包含风格/情感/节奏/乐器等）
返回格式：
- 成功：音乐URL
- 失败：{ error }


7. 音频鼓点检测工具 detect_rhythm_points, 基于librosa检测音频中的鼓点时间戳。
参数说明：
- audio_file (必需): 音频URL（mp3/wav/aac/flac/m4a）
返回格式：
- content/result: 鼓点时间戳等信息
- code: 0 表示成功
- msg: 执行状态消息

8. 视频变速工具 video_edit_speed, 基于moviepy进行视频变速处理（加速/减速）。
参数说明：
- video_path (必需): 视频URL
- speed (必需): 变速倍数（0.1-10.0，正数，小于1减速，大于1加速）
返回格式：
- content: { type: "video", value: 处理后视频URL, suffix: "mp4", format: "url" }
- result: 预留字段
- code: 0 表示成功
- msg: 执行状态消息

9. 视频剪辑工具 video_edit_cut, 基于moviepy按时间范围精确剪切视频。
参数说明：
- video_path (必需): 视频URL
- start_time (必需): 开始时间（秒）
- end_time (必需): 结束时间（秒）
返回格式：
- content: { type: "video", value: 剪辑后视频URL, suffix: "mp4", format: "url" }
- result: 预留字段
- code: 0 表示成功
- msg: 执行状态消息

10. 视频配音工具 add_tts_to_video，可以给视频添加TTS和字幕，必须包含video_url、text两个输入参数, 传入的视频需要是视频片段而不是video_final_assembler合成后的完整视频
参数说明：
- video_url (必需): 原始视频的URL地址
- text (必需): 需要转换为语音的文本内容。建议长度：5-10字符，过长文本会自动分段处理
- end_time (必需): 结束时间（秒）
返回格式：
- content: { type: "video", value: 配音后视频URL, suffix: "mp4", format: "url" }
- result: 预留字段
- code: 0 表示成功
- msg: 执行状态消息