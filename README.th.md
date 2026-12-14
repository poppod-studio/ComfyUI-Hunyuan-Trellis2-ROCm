# ComfyUI-Hunyuan-Trellis2-ROCm

**ลง texture แบบ PBR ของ TRELLIS.2 บน mesh ใดก็ได้ใน ComfyUI เช่น shape ผิวเรียบจาก Hunyuan3D 2.1 เขียนด้วย PyTorch ล้วน ไม่ต้อง compile อะไร และรันบนการ์ด AMD (ROCm บน Windows) ได้**

[English](README.md)

![รูป input และผลลัพธ์ที่ลง texture แล้วจาก 4 ด้าน](docs/images/hero.png)

ขั้นตอนคือ รูป → shape จาก Hunyuan3D 2.1 → TRELLIS.2 **สร้าง texture ลงบน shape นั้นโดยตรง** → ได้ไฟล์ GLB ที่มี base color,
metallic และ roughness ทดสอบบน AMD RX 7800 XT 16 GB กับ ComfyUI 0.48

## ทำไมต้องมี

ใน ComfyUI นั้น Hunyuan3D 2.1 สร้าง shape ได้สวย แต่ขั้นลง texture ต้องใช้ CUDA และ VRAM ประมาณ 21 GB
ส่วน TRELLIS.2 ลง texture แบบ PBR ได้ดี แต่**ใช้ได้กับ shape latent ของตัวเองเท่านั้น** ComfyUI ไม่มีทางแปลง mesh จากที่อื่นเข้าไปเป็น latent ได้
ถ้าใช้วิธีสร้าง shape ของ TRELLIS.2 ขึ้นมาอีกอันแล้ว bake สีไปลง mesh ของ Hunyuan สีจะเลอะและคล้ำ เพราะ shape สองอันไม่ตรงกัน:

![ก่อน / หลัง](docs/images/before_after.png)

pack นี้เติมชิ้นที่ขาด: **`Trellis2EncodeMesh`** แปลง mesh ใดก็ได้เป็น shape latent ของ TRELLIS.2
แล้วให้ node ลง texture ของ TRELLIS.2 ที่มีอยู่แล้วใน ComfyUI วาดลงบนรูปทรงจริงในรอบเดียว

## มีอะไรใน pack

| Node | หน้าที่ |
|---|---|
| **Trellis2 Encode Mesh** | แปลง mesh เป็น shape latent ของ TRELLIS.2 (ความละเอียด 512 / 1024 / 1536) และส่งออก mesh ที่ normalize แล้ว (ใช้ bake) กับ transform สำหรับคืนขนาดและท่าเดิม |
| **Apply Mesh Transform** | ใช้หรือย้อน `MESH_TRANSFORM` |
| **Align Mesh To Reference** | จัด mesh หนึ่งให้ซ้อนกับอีกอัน (ค้นหาการสลับแกน 48 แบบ × การหมุน yaw แล้วตามด้วย ICP) ใช้เมื่อ model สองตัวหันคนละทาง |
| ROCm linalg fallback (ไม่ใช่ node) | บน torch build ของ ROCm ถ้าฟังก์ชัน `torch.linalg` พังบน GPU (hipBLAS LU, ไม่มี MAGMA) จะย้ายไปคำนวณบน CPU แทน ทำให้ `UnwrapMesh` และ `spark-attn` ของ ComfyUI 0.48 ใช้ได้บน AMD Windows |

ใน [`example_workflows/`](example_workflows/) มี workflow พร้อมใช้สองแบบ คือ **fast** (1024) และ **quality** (1536)

## หลักการ (ย่อ)

1. **Port flexible dual grid ของ TRELLIS.2 มาเป็น PyTorch ล้วน** (ของเดิมคือ `o-voxel` ที่เขียนด้วย C++/CUDA) แปลง mesh เป็น voxel
   แล้วคำนวณ dual vertex ของแต่ละ voxel
2. **สร้าง shape encoder ของ TRELLIS.2 ขึ้นใหม่จาก sparse module ที่มีอยู่ใน ComfyUI** โหลด checkpoint ที่ Microsoft ปล่อยออกมาได้ตรงๆ
   แล้ว encode grid เป็น shape latent
3. ใช้ node ของ ComfyUI เอง (`Trellis2TextureStage` → `KSampler` → `VaeDecodeTextureTrellis`) สร้างสี PBR ใน voxel
   แล้ว bake ลง UV ที่ unwrap ด้วย GPU และย้าย mesh กลับไปที่ขนาดและท่าเดิม

รายละเอียดเต็ม: [docs/how-it-works.md](docs/how-it-works.md)

## ผลลัพธ์ (RX 7800 XT, รูปทดสอบ 1 รูป)

| Config | เวลารวม | หมายเหตุ |
|---|---|---|
| เวอร์ชันแรกที่ใช้ได้ (ComfyUI 0.45, 1024, unwrap UV บน CPU) | 645 วิ | |
| **quality**: 1536 + unwrap บน GPU + INT8 attention (0.48) | ≈620 วิ (~10 นาที) | texture คมที่สุด |
| **fast**: 1024 + unwrap บน GPU + INT8 attention (0.48) | 447 วิ (~7.5 นาที) | |

ส่วนที่ช่วยมากที่สุดหาเจอจากการวัดเวลาของทุก node ไม่ได้มาจากการเดา คือ unwrap UV บน GPU (202 → 48 วิ) และ INT8 attention ในช่วงลง texture
ที่ 1536 (329 → 121 วิ โดยภาพไม่ต่าง) sparse attention เร็วกว่านี้อีก แต่สีเพี้ยน
รายละเอียดและข้อมูลดิบ: [docs/benchmarks.md](docs/benchmarks.md)

## ติดตั้ง

1. ใช้ ComfyUI **0.48 ขึ้นไป** (ตัว node ใช้กับ 0.45 ได้ ดู[วิธี setup](docs/setup.md#run))
2. `cd ComfyUI/custom_nodes && git clone https://github.com/poppod-studio/ComfyUI-Hunyuan-Trellis2-ROCm` แล้ว restart
3. ดาวน์โหลด model ตามรายการใน [docs/setup.md](docs/setup.md#download-the-models) ไฟล์ที่ต้องโหลดเพิ่มจาก template TRELLIS.2 / Hunyuan
   ของ ComfyUI มีแค่ `shape_enc_next_dc_f16c32_fp16.safetensors` ของ Microsoft → `models/vae/`
4. เปิด `example_workflows/hunyuan21_trellis2_texture_quality.json` เลือกรูป แล้วกด Queue

ไม่ต้องลง Python package เพิ่ม ไม่ต้อง compile อะไร

## เครดิตและงานที่เกี่ยวข้อง

ต่อยอดจาก [microsoft/TRELLIS.2](https://github.com/microsoft/TRELLIS.2) (วิธีการ, อัลกอริทึม dual grid, weight ของ encoder),
node TRELLIS.2 / Hunyuan3D ใน [ComfyUI](https://github.com/Comfy-Org/ComfyUI) และ [Hunyuan3D 2.1](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1)
[ComfyUI-Hi3D](https://github.com/thatname/ComfyUI-Hi3D) มี node encode mesh ที่ใช้แนวคิดเดียวกัน (แต่ต้องใช้ CUDA และ `o_voxel` ที่ compile แล้ว)
ส่วน [ComfyUI-3D-rocm](https://github.com/TwelveNights/ComfyUI-3D-rocm) ทำรูปเป็น 3D พร้อม texture บน AMD เหมือนกัน แต่ใช้ Hunyuan Paint แทน TRELLIS.2
แนวคิดแต่ละส่วนมาจากไหน: [docs/related-work.md](docs/related-work.md)

## ข้อจำกัด

- ทดสอบบนการ์ด AMD ตัวเดียวและ Windows เครื่องเดียว ยังไม่ได้ทดสอบบน NVIDIA และ Linux
- benchmark ใช้รูปทดสอบรูปเดียว ยังไม่ได้วัดกับตัวละคร สัตว์ หรือ props แบบ hard-surface
- ไม่ได้ทำ retopology ของ mesh ใช้กับ props และฉากได้ แต่ยังไม่เหมาะกับการเอาไป rig
- ด้านหลังของวัตถุ TRELLIS.2 สร้างขึ้นเองจากรูปมุมเดียว อาจมีรายละเอียดแปลกปลอมโผล่มา

## License

GPL-3.0 (เหมือน ComfyUI) ส่วนโค้ดที่ port มาจาก TRELLIS.2 เป็น MIT ดู [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)
ซึ่งมี license ของ model ที่ workflow ใช้ด้วย (license ของ Hunyuan3D 2.1 ไม่ครอบคลุม EU, UK และเกาหลีใต้)
