# MobileNetV2 — inverted residuals and linear bottlenecks

MobileNetV2 keeps few channels between blocks and temporarily expands them inside each block. A small spatial filter operates independently on each expanded channel. A learned linear projection mixes the channels back together. Omitting a rectifier on this narrow output lets negative features reach the next block. In Sandler and colleagues' ImageNet comparison, the 224-pixel, width-1 model reached 72.0% top-1 accuracy in 75 ms on one large core of a Pixel 1 phone, versus 70.6% in 113 ms for MobileNetV1. That comparison supports this complete classifier at that operating point. The paper's ablations provide narrower evidence about where to place the rectifier and shortcut. [Supplied arXiv v4, §§3–6 and Table 4](https://arxiv.org/pdf/1801.04381v4)

## What changed

MobileNetV1 had already separated spatial filtering from channel mixing. Its depthwise convolution applies one filter per input channel, followed by a pointwise convolution that mixes all channels at each position. Both have a rectifier. A bottleneck ResNet block instead narrows the input with a pointwise map, applies a dense spatial convolution, and expands again. Its identity shortcut bypasses the narrower middle. MobileNetV2 puts that shortcut between the **narrow** states and moves the nonlinear work into the **wide** middle, using depthwise spatial filters there. It inherits residual addition, depthwise filtering, normalization, width scaling and ordinary supervised training. The contribution also includes a low-memory inference schedule and separable prediction layers for object detection. [MobileNetV1, §3 and Fig. 3](https://arxiv.org/pdf/1704.04861) · [ResNet, Fig. 5](https://arxiv.org/pdf/1512.03385) · [MobileNetV2, Figs. 2–4](https://arxiv.org/pdf/1801.04381v4)

Why leave the narrow projection linear? Two negative coordinates clipped to zero can become indistinguishable. Expanding first gives multiple learned directions in which the same information might survive clipping. Figure 1 illustrates this on a randomly embedded spiral. The appendix analyzes ordinary rectification under assumptions about the embedding and active rows. A real block has trained filters, normalization, a capped rectifier and sometimes a stride that discards samples. Invertibility of the full block does not follow. Appendix Figure 7 counts positive channels by layer before and after training. The trained distributions spread around similar means. Counts alone cannot establish that the corresponding rows are independent or that positive values stayed below the cap. [Paper, §§3.2–3.4, Appendix A](https://arxiv.org/pdf/1801.04381v4)

## Build the backbone and classifier

Inputs. Use an image batch `X[B,H,W,C]` in channels-last order with positive dimensions. A classification checkpoint expects its recorded image preprocessing, channel order and class index map. The standard stem takes three channels. A pointwise convolution `PW(x,W) = x @ W` contracts the last axis with a kernel shaped `[inputs,outputs]` at every pixel. `DW` uses a separate 3-by-3 kernel per channel with multiplier one. `Conv3` mixes all input channels. For either spatial convolution use cross-correlation and zero padding. On each axis of length `L`, stride `s`, dilation `r`, compute `O=ceil(L/s)`, `p=max(0,(O-1)*s+2*r+1-L)`; place `floor(p/2)` zeros before and the rest after. This is TensorFlow's default SAME alignment. The optional fixed-padding release route places `r` zeros on each side and then uses VALID. Even-sized stride-two inputs can produce equal shapes with different sample origins.

Inputs. Each convolution in the backbone has its own batch normalization (`BN`) with learned channel scale and offset and stored moving mean and variance. `BN(v,L,mode)` uses batch-and-spatial channel moments for training and stored moments for evaluation. It returns the scaled, shifted normalized value using the layer's positive epsilon. A training forward schedules one moving-moment update per BN with its configured decay. A frozen BN uses evaluation mode. `R(v)=min(6,max(0,v))` is the capped rectified linear unit (ReLU6). `L` below selects the current layer's own weights. Equal-shaped repeats have separate weights. Normalized convolutions omit a bias. A projection has BN and no rectifier. A classifier has a bias and no BN.

```text
round_width(v):
    q = max(8, 8 * floor((v + 4) / 8))
    if q < 0.9*v: q += 8
    return q

block(x, t, c, s, r, L, mode, gate):
    C = channels(x)
    E = C if t == 1 else round_width(t*C)
    u = x
    if E > C: u = R(BN(PW(x, L.expand[C,E]), L.en, mode))
    z = R(BN(DW(u, L.depth[3,3,E], stride=s, dilation=r), L.dn, mode))
    if gate exists: z = channel_gate(z, gate)
    p = BN(PW(z, L.project[E,c]), L.pn, mode)
    y = p + x if s == 1 and C == c else p
    return y, u

backbone(X, alpha, os, final_layer, want_detector_tap, gate, mode, finegrain):
    require alpha > 0 and os in {8,16,32} and final_layer in {18,19}
    x = R(BN(Conv3(X, stem[out=round_width(32*alpha)], stride=2, dilation=1), stem_bn, mode))
    stage_rows = [(1,16,1,1), (6,24,2,2), (6,32,3,2), (6,64,4,2),
                  (6,96,3,1), (6,160,3,2), (6,320,1,1)]
    layer = 1; current_stride = 2; rate = 1; tap = absent
    for (t, base_width, repeats, first_stride) in stage_rows:
        c = round_width(base_width*alpha)
        for j in 0 .. repeats-1:
            layer += 1
            planned = first_stride if j == 0 else 1
            if current_stride == os:
                s = 1; r = rate; rate *= planned
            else:
                s = planned; r = 1; current_stride *= s
            g = gate if layer == 14 else absent
            x, expanded = block(x,t,c,s,r,weights[layer],mode,g)
            if layer == 15 and want_detector_tap: tap = expanded
    if final_layer == 18: return x, tap
    last = 1280 if finegrain and alpha < 1 else round_width(1280*alpha)
    return R(BN(PW(x,last_kernel[channels(x),last]),last_bn,mode)), tap

classify(X, model, backbone_mode, drop_keep):
    f, _ = backbone(X,model.alpha,32,19,false,model.gate,backbone_mode,model.finegrain)
    v = mean(f,axes=[height,width])
    if drop_keep < 1: v = inverted_dropout(v, keep=drop_keep)
    return v @ model.head_weight + model.head_bias                 # [B,K]

predict(X, model):
    logits = classify(X,model,eval,1)
    return argmax(logits, axis=class, tie=lowest_index)            # map through class index
```

The tuple fields are expansion ratio, output width, repetitions and first stride. At width 1 and 224 pixels the spatial outputs are 112 after the stem, then 112, 56, 28, 14, 14, 7 and 7. The seven rows sum to **17 blocks**. Counting the stem and the final pointwise map gives 19 backbone operations in the Slim specification. Section 4's prose calls 19 layers residual bottlenecks, which disagrees with Table 2 and the release. The first block goes from 32 channels to 16. Table 1 draws expansion generically, but Slim skips its convolution, normalization and activation when the inner and input widths coincide. A block from 96 to 160 expands to 576 before its stride-two filter. At width 1 only ten blocks get a shortcut. Slim tests the actual rounded widths and effective stride, including when a smaller output stride replaces planned downsampling with dilation. [Paper, Tables 1–2](https://arxiv.org/pdf/1801.04381v4) · [Slim specification and small-width option](https://github.com/tensorflow/models/blob/1bfe1df1c37f341338cb2e00bf67a1c1c82f42ef/research/slim/nets/mobilenet/mobilenet_v2.py) · [Slim block](https://github.com/tensorflow/models/blob/1bfe1df1c37f341338cb2e00bf67a1c1c82f42ef/research/slim/nets/mobilenet/conv_blocks.py)

The published small-width classifier keeps its terminal feature width at 1280. The pinned builder scales that layer by default. Set `finegrain_classification_mode=True` to reproduce the stated width rule. The released builder also defaults to 1001 class slots. Inspect the checkpoint's background convention, labels and preprocessing before evaluating. Neither a class index offset nor a width change can be inferred from an image. The pooled vector has exactly one value per terminal channel for any input resolution. For example, a negative projected value of −3 and a matching skip value of 1 leave −2 for the next block. Inserting a rectifier after the sum erases that signal. At a stride-two transition the same positions cannot simply be added. [Slim head, pooling and training scope](https://github.com/tensorflow/models/blob/1bfe1df1c37f341338cb2e00bf67a1c1c82f42ef/research/slim/nets/mobilenet/mobilenet.py)

Inputs. The following single-worker training example uses finite images, labels in `0..K-1`, a nonempty batch and a seeded random generator. `RMSProp` is root mean square propagation with momentum. The example uses an uncentered accumulator, positive epsilon and explicit initial accumulator ones and momentum zeros. These optimizer details form a portable choice. `trainable` is the explicitly selected parameter group. A frozen backbone uses its stored moments. Run a comparison from the same initial data order and dropout generator state.

```text
train_batch(X, labels, model, trainable, backbone_mode, keep, rate, lambda, state):
    begin tentative copy of weights, optimizer slots, BN buffers, generator and step
    logits = classify(X,model,backbone_mode,keep)
    loss = mean_i(logsumexp(logits[i,:]) - logits[i,labels[i]])
    loss += (lambda/2) * sum(W*W over selected trainable regularized kernel entries)
    gradients = differentiate(loss, trainable)                    # gradient through the whole forward
    for w in trainable:
        g = gradients[w]
        state.square[w] = 0.9*state.square[w] + 0.1*g*g
        eta = rate if rate is scalar else rate[w]
        state.velocity[w] = 0.9*state.velocity[w] + eta*g/sqrt(state.square[w]+state.eps)
        w -= state.velocity[w]
    if loss, logits, gradients, updated weights, BN buffers or slots contain nonfinite values:
        discard tentative changes including generator advance; return failure
    commit all tentative changes including BN updates and step+1; return loss
```

Section 6.1 reports 16 asynchronous graphics-processing workers, batch size 96, RMSProp decay and momentum 0.9, initial learning rate 0.045, multiplication by 0.98 each epoch and weight decay 0.00004. The pinned training scope sets dropout keep probability to 0.8, moving-statistic decay to 0.997 and convolution kernel initialization to a truncated normal with requested standard deviation 0.09. It applies L2 to standard convolutions and excludes depthwise weights; BN parameters and biases are outside that penalty. Match epsilon, preprocessing, running statistics, label encoding and optimizer slots to the actual graph for continuation. Save weights, moments, slots, scheduler, sampling position and randomness together. The tutorial's mean label loss, update transaction and single-worker schedule do not reconstruct asynchronous scheduling or an exact original run. Validation reads a committed model, disables dropout and uses stored BN moments. [Paper, §6.1](https://arxiv.org/pdf/1801.04381v4) · [Slim training scope](https://github.com/tensorflow/models/blob/1bfe1df1c37f341338cb2e00bf67a1c1c82f42ef/research/slim/nets/mobilenet/mobilenet.py)

## Compute, memory and measured latency

For a single image let $A=HW$, $A'=H'W'$, $C$ and $D$ be input and output widths, and $E$ the expanded width. The multiply-add count is $ACE+A'E(9+D)$ if expansion runs. Delete the first term when it is skipped. The corresponding convolution weights number $CE+9E+ED$ before BN parameters, again omitting $CE$ if skipped. Charging the expansion at $A'$ undercounts a stride-two block. The paper's 16-bit activation comparison in Table 3 estimates a largest materialized feature tensor around 400 thousand bytes for V2 versus 1.6 million for V1 under its scheduling assumptions. At width 1 the standalone stem in the backbone above materializes 112 × 112 × 32 values, or 802,816 bytes at 16 bits, even before other live buffers. Table 3 explicitly assumes the §5 trick for this first layer. To approach that accounting, fuse the stem with the no-expansion, no-shortcut first block as shown below. Whole-application peak memory also includes concurrently live tensors, weights and kernel workspace.

Inputs. A memory-limited inference caller may replace an ordinary **ungated** block with the following one. Use eval BN with stored moments, the same padding, channel order and nonempty disjoint channel slices covering `0..E-1`. `en[I]` and `dn[I]` select all four BN fields for those channels. No detector may retain the full expanded tap from this block under this memory bound. Accumulate in a chosen floating-point accumulation precision.

```text
stream_block(x,t,c,s,r,L,slices):
    C = channels(x); E = C if t == 1 else round_width(t*C)
    a = zeros([batch(x), ceil(height(x)/s), ceil(width(x)/s), c])
    for I in slices:
        if E > C: u = R(BN(PW(x,L.expand[:,I]),L.en[I],eval))
        else:     u = x[:,:,:,I]
        z = R(BN(DW(u,L.depth[:,:,I],stride=s,dilation=r),L.dn[I],eval))
        a += PW(z,L.project[I,:])                                  # no projection BN yet
    p = BN(a,L.pn,eval)
    return p + x if s == 1 and C == c else p

# Optional fused stem and layer 2 for the 1.0-width inference model.
stream_start(X, slices_of_32):
    H2 = ceil(height(X)/2); W2 = ceil(width(X)/2)
    a = zeros([batch(X),H2,W2,16])
    for I in slices_of_32:
        u = R(BN(Conv3(X,stem[:,:,:,I],stride=2,dilation=1),stem_bn[I],eval))
        z = R(BN(DW(u,weights[2].depth[:,:,I],stride=1,dilation=1),weights[2].dn[I],eval))
        a += PW(z,weights[2].project[I,:])
    return BN(a,weights[2].pn,eval)

# Replace the initialization before backbone's stage loop; do not compute the full stem first.
if streaming_enabled and alpha == 1 and mode == eval:
    x = stream_start(X,partition(32,max_channels_per_slice)); layer = 2
    stage_rows = stage_rows[1:]                            # start at the 24-channel stage
else:
    x = R(BN(Conv3(X,stem[out=round_width(32*alpha)],stride=2,dilation=1),stem_bn,mode))
    layer = 1
current_stride = 2; rate = 1; tap = absent

# In backbone's inner loop, in place of the block call for an eligible later layer:
if streaming_enabled and mode == eval and g is absent and not (layer == 15 and want_detector_tap):
    x = stream_block(x,t,c,s,r,weights[layer],partition(channels(x) if t == 1 else round_width(t*channels(x)), max_channels_per_slice))
else:
    x, expanded = block(x,t,c,s,r,weights[layer],mode,g)
    if layer == 15 and want_detector_tap: tap = expanded
# Keep the rest of backbone and its caller, including its head, unchanged.
```

With two channel slices contributing 2 and 3 to one output coordinate and projection BN acting as $a\mapsto a+1$, the dense and streamed paths both return 6 before the skip. Applying BN separately produces 7. Floating-point summation order can change the last bits. The fused start requires a partition of all 32 output channels and one 16-channel accumulator; it still needs the input and current chunk's workspace. Chunk size changes workspace, allocation and kernel utilization without reducing the multiply-add count. Section 5.1 reports 2–5 chunks as useful on the authors' implementation. Slim's optional `split_conv` pairs slices of inputs and outputs in separate groups, then concatenates them. That changes connectivity and cannot provide the dense sum above. For training, backpropagation needs intermediate values or their recomputation, gradient and optimizer storage. Inference memory accounting cannot be carried over to a complete update. Measure the exported graph on the target hardware, including input size, precision, threads, batch, warmup and peak workspace. [Paper, §5.1 and Tables 3–4](https://arxiv.org/pdf/1801.04381v4) · [Slim split convolution](https://github.com/tensorflow/models/blob/1bfe1df1c37f341338cb2e00bf67a1c1c82f42ef/research/slim/nets/mobilenet/conv_blocks.py)

## Spatial predictions need earlier features

**Detection.** The paper's lightweight Single Shot Detector (SSDLite) separates each detection head's spatial convolution from its channel mixing. For a 320-square input, the first predictor reads the 20-by-20, 576-channel expansion of Slim layer 15 *before* it downsamples. The second reads layer 19's 10-by-10, 1280-channel output. Four smaller maps follow. Global pooling would erase the anchor's location. The pseudocode instantiates the exposed predictor interface with the later public release's box coder and score convention. That configuration resizes to 300 pixels and uses 90 label slots for the noncontiguous category IDs. Table 5 describes an 80-class head and Table 6 reports 320-pixel models. Do not use the public configuration to assert an exact reproduction. [Paper, §6.2 and Tables 5–6](https://arxiv.org/pdf/1801.04381v4) · [Feature taps](https://github.com/tensorflow/models/blob/1bfe1df1c37f341338cb2e00bf67a1c1c82f42ef/research/object_detection/models/ssd_mobilenet_v2_feature_extractor.py) · [Later public configuration](https://github.com/tensorflow/models/blob/57e075203f8fba8d85e6b74f17f63d0a07da233a/research/object_detection/samples/configs/ssdlite_mobilenet_v2_coco.config)

Inputs. Detector inference uses width 1, six ordered feature levels, independent pretrained kernels for the box and class branches of each level, continuous normalized anchor centers and strictly positive sizes, and a slot-to-category map that also identifies unused slots. The public detector consumes resized RGB values mapped from [0,255] to [−1,1]. The caller performs the checkpoint's resize before entry, 300 square for the later configuration and 320 square for the paper comparison. The box coordinates below refer to that full, unpadded frame. Anchor index `(level,row,col,a)` is the same in the configured anchor grid, four-offset tensor, and class tensor. Box offsets are ordered `dy,dx,dh,dw`. Slot 0 is background. In the public configuration, slots 1 through 90 participate in suppression, including slots without a COCO category. The returned raw foreground index is the slot minus one. `point(z,out)` in extra layers means that layer's 1-by-1 convolution to `out` channels followed by eval BN and ReLU6; `spatial(z,s)` means its depthwise 3-by-3 convolution with SAME alignment, stride `s`, eval BN and ReLU6. Here IoU is intersection area divided by union area (zero for disjoint boxes). Every call names distinct pretrained weights through its level and branch. Final linear predictor maps include a bias.

```text
detect(resized_rgb, detector, anchors, label_map):
    require resized_rgb has the checkpoint's configured square size, three RGB channels and values in [0,255]
    X = (2/255) * float(resized_rgb) - 1
    deep, early = backbone(X,1,32,19,true,absent,eval,false)
    maps = [early,deep]
    for out in [512,256,256,128]:
        v = point(maps[-1],out/2); maps.append(point(spatial(v,2),out))
    rows = empty list per image
    for l,f in enumerate(maps):
        A = anchors_per_cell[l]; K = total_class_slots
        D = reshape(linear_point(spatial_box[l](f,1),4*A), [B,H_l,W_l,A,4])
        S = reshape(linear_point(spatial_class[l](f,1),K*A), [B,H_l,W_l,A,K])
        for b,h,w,a in grid(B,H_l,W_l,A):
            key = (l,h,w,a); ay,ax,ah,aw = anchors[key]
            dy,dx,dh,dw = D[b,h,w,a,:]
            cy,cx = ay+ah*dy/10, ax+aw*dx/10
            bh,bw = ah*exp(dh/5), aw*exp(dw/5)
            box = (cy-bh/2,cx-bw/2,cy+bh/2,cx+bw/2)
            if any decoded coordinate or score logit for this anchor is nonfinite: return failure
            for k in 1 .. K-1:
                p = sigmoid(S[b,h,w,a,k])
                if p > score_threshold: rows[b].append((k-1,p,box,key))
    for b in images:
        retained = []
        for raw_class in 0 .. K-2:
            q = rows[b] with class == raw_class, sorted by descending score then key
            count = 0
            while q is nonempty and count < per_class_limit:
                best = q.pop_first(); retained.append(best); count += 1
                q = [row for row in q if IoU(row.box,best.box) <= overlap_threshold]
        for row in retained: row.box = clip_to_unit_square(row.box)
        retained = [row for row in retained if area(row.box) > 0]
        sort retained by descending score, then raw class and key
        top = first global_limit rows (empty if none passed)
        result[b] = [(row.raw_class,label_map.get(row.raw_class+1,unassigned),row.score,
                      row.box,row.key) for row in top]
    return result
```

Here a zero box offset decodes exactly the associated anchor before clipping. A strong score from the other anchor in the same cell must select that other anchor's offsets. The public configuration uses a score threshold of $10^{-8}$, overlap threshold 0.6 and caps of 100 per class and per image. Suppression compares raw decoded boxes. Two otherwise identical boxes with vertical spans [−1,1] and [0,1] have overlap 0.5 before clipping and 1 afterward. At threshold 0.6 both survive suppression and can produce duplicate clipped coordinates. An unused class slot can consume a place in the global cap. Filter unassigned slots only when presenting category names. The tie order above is a portable convention. [Release postprocessing](https://github.com/tensorflow/models/blob/57e075203f8fba8d85e6b74f17f63d0a07da233a/research/object_detection/core/post_processing.py) · [Release score slicing](https://github.com/tensorflow/models/blob/57e075203f8fba8d85e6b74f17f63d0a07da233a/research/object_detection/meta_architectures/ssd_meta_arch.py) The task also requires box supervision and an anchor matcher to train a new detector. Keep those inherited SSD components and the host's coordinate transformation back to the source image when adapting the head. [Published box head](https://github.com/tensorflow/models/blob/57e075203f8fba8d85e6b74f17f63d0a07da233a/research/object_detection/predictors/heads/box_head.py) · [Class head](https://github.com/tensorflow/models/blob/57e075203f8fba8d85e6b74f17f63d0a07da233a/research/object_detection/predictors/heads/class_head.py)

**Segmentation.** The starred DeepLabv3 in Table 7 stops at layer 18's 320 channels instead of layer 19's 1280. Set output stride to 16 or 8. Both released dense backbones map RGB pixels using (2/255) times the pixel value minus 1, so a black pixel maps to −1. The first replaced stride uses the current dilation; subsequent spatial filters use the increased dilation. The paper compares parallel atrous spatial pyramid pooling branches (three different dilation rates), a pointwise branch and an image-pooling branch. Its mobile candidate keeps the latter two and drops the three atrous branches. For a host with a trained dense head, preserve its feature transforms, pooling, spatial alignment, class channels and resize convention. The following compact candidate implements that two-branch interface; its head weights and interpolation settings require fitting or a matching export. [Paper, §6.3, Table 7 and Appendix B](https://arxiv.org/pdf/1801.04381v4) · [Author DeepLab endpoint](https://github.com/tensorflow/models/blob/1bfe1df1c37f341338cb2e00bf67a1c1c82f42ef/research/deeplab/core/feature_extractor.py)

Inputs. Segmentation uses a positive-sized image and trained per-pixel classifier with foreground and background classes. The illustrative head has separate learned pointwise kernels and BN per normalized map, a linear biased logits map, and bilinear interpolation with half-pixel centers and edge clamping for this proposed port.

```text
segment(rgb, head):
    require three RGB channels with values in [0,255]
    X = (2/255) * float(rgb) - 1
    f, _ = backbone(X,1,16,18,false,absent,eval,false)
    local = R(BN(PW(f,head.local),head.bn_local,eval))
    v = R(BN(PW(mean(f,axes=[height,width],keepdims=true),head.global),head.bn_global,eval))
    both = concat_channels(local,broadcast_spatially(v,height(f),width(f)))
    joined = R(BN(PW(both,head.mix),head.bn_mix,eval))
    scores = PW(joined,head.class_kernel) + head.class_bias
    full = bilinear_resize(scores,height(X),width(X),half_pixel_centers=true)
    return argmax(full,axis=class,tie=lowest_index)                   # [B,H,W]
```

At 512 square and output stride 16 the mobile head sees a 32-square map. The classifier predicts at each original image position after resizing the scores. Resizing discrete class IDs would mix category numbers. A pooled classifier is a poor substitute for a labeled mask, and none of these RGB checkpoints supplies a meaningful spatial neighborhood or class map for an unordered table of patient records.

## What the comparisons support

| Comparison | Observation | What affects the decision |
| --- | --- | --- |
| ImageNet, Table 4 | V1 to V2 moves from 575 to 300 million multiply-adds and 4.2 to 3.4 million parameters at the reported 70.6% and 72.0%. Width-1.4 V2 reaches 74.7% in 143 ms versus 75 ms at width 1. | Timings use TensorFlow Lite on a single large Pixel 1 core. Neither changing the engine nor buying another device preserves these times. The pinned release's checkpoint table gives 71.8% and 73.8 ms for its width-1, 224 entry. |
| ImageNet, Figs. 5–6 | Fig. 5 plots top-1 against multiply-adds on an unevenly spaced horizontal scale. Both width and image size vary. Fig. 6 tracks accuracy against training steps. The linear-bottleneck trace finishes above its rectified counterpart. Narrow shortcuts finish above wide shortcuts and both finish above no shortcut. | Neither graph gives a seed interval. Optimization, clipping, capacity, model allocation and training settings can change the ordering. To distinguish clipping from ease of optimization, hold width, stride, resources and data fixed, compare rectifier placements across seeds, and track saturation and gradient flow with validation accuracy. |
| COCO detection, Tables 5–6 | The reported predictor comparison is 14.8M versus 2.1M parameters and 1.25B versus 0.35B multiply-adds. Whole 320-square V1/V2 SSDLite detectors achieve 22.2/22.1 mean average precision and 270/200 ms on trainval35k to test-dev. V2 totals 4.3M parameters and 0.8B multiply-adds. | Table 6 favors V1 by 0.1 point on the stated metric, despite the surrounding claim about accuracy. The runtime is an internal TensorFlow Lite build on the large Pixel 1 core. Predictor and whole-model costs have different boundaries. |
| PASCAL VOC 2012 segmentation, Table 7 | With COCO pretraining, extra annotations and a single 512-square input, output stride 16 on V2* gives 75.70% mean intersection-over-union at 5.8B multiply-adds with the pyramid, versus 75.32% at 2.75B without. Output stride 8 plus multiscale/flipped testing without the pyramid reaches 77.33% at 152.6B. | The first pair isolates the reported head change more closely. The second also changes the inference strategy. Fig. 8 shows selected masks, including finer animal and rider outlines. It cannot give a prevalence of boundary errors or device latency. |

Figures 2–4 show the orientation of the residual paths, including the absence of an addition in the downsampling example. None specifies how the runtime schedules intermediate storage. Table 3 and §5.1 address that separate decision. [Supplied figures and tables](https://arxiv.org/pdf/1801.04381v4) · [Author checkpoint table](https://github.com/tensorflow/models/blob/1bfe1df1c37f341338cb2e00bf67a1c1c82f42ef/research/slim/nets/mobilenet/README.md)

## A checkpoint-preserving change for an existing classifier

If a camera classifier with suitable labels often confuses cases distinguished by scene context, try making the channel gains in **one** late block depend on the whole image. First compare with the existing classifier at its deployed crop, resolution and device budget. An image-wide gain can suppress useful evidence on small objects or shift when the background changes. A higher input resolution addresses a different failure, lost fine detail, at greater cost throughout the backbone. Fixed latency requirements can rule out both. Global channel gating already appears in squeeze-and-excitation networks and after expanded depthwise filters in MnasNet/MobileNetV3. The conversion below is a proposed training experiment using a scaled sigmoid to preserve an existing V2 classifier at insertion. MobileNetV3's complete model changes widths, nonlinearities and other layers and uses hardware-aware search. Its results do not measure this conversion. [Squeeze-and-excitation, §3](https://arxiv.org/pdf/1709.01507) · [MobileNetV3, §§3–5](https://arxiv.org/pdf/1905.02244v5)

Inputs. Start with a trained width-1 classifier and the same classes, pixel transform and spatial resolution. Install the gate at layer 14 after the depthwise activation and before projection. That block is stride one, with 96 input/output channels and 576 internal channels. `E=576`; choose a positive hidden width `d` that fits the deployment budget (for example 16). `W1[E,d]` has independently initialized columns, `W2[d,E]` starts at zero, and this gate has no biases, normalization, dropout or mutable buffers. The same gate weights serve every position, while each image supplies its own descriptor.

```text
convert(base, d, rng):
    new = independent_copy(base)                       # includes BN buffers, head, maps, metadata
    new.gate.W1 = sample_normal(rng, mean=0, std=sqrt(2/576), shape=[576,d])
    new.gate.W2 = zeros([d,576])
    return new                                         # backbone installs it only at layer 14

channel_gate(z, g):
    m = mean(z, axes=[height,width])                   # [B,E]
    h = max(0, m @ g.W1)
    gain = 2 * sigmoid(h @ g.W2)                       # [B,E]
    return z * gain[:,None,None,:]

fit_gate(base, batches, d, schedule, rng):
    new = convert(base,d,rng)
    state = fresh_RMSProp_slots_for(new.gate, square=1, velocity=0, eps=schedule.eps)
    for step, (X,label) in batches:
        loss = train_batch(X,label,new,{new.gate.W1,new.gate.W2},eval,1,
                           schedule.rate(step),0,state)
        if loss is failure: stop and retain the last committed model
    return new                                         # deploy predict(X,new)
```

At insertion, every gain equals 1 for any finite feature tensor and the derivative through the gain with respect to the features is zero. Thus the gated tensor and its input derivative match the original in real arithmetic. All retained paths, BN states and the head are copied. This example starts a **fresh fine-tune** with frozen host weights and BN, no dropout, no weight penalty and zero optimizer momentum. On its first accepted batch the output matrix can move when an active hidden feature meets a nonzero downstream signal. The inner matrix has zero task gradient because the output matrix is zero. If the gate instead used an ordinary sigmoid at zero, the projected branch would begin at half strength. With one positive hidden value of 2, feature value 3 and upstream derivative 1, the corresponding output weight receives $2\cdot3\cdot(2/4)=3$; the inner weight stays fixed. Independent columns and nonzero positive hidden responses let columns learn different gains once the outer weights move. If every hidden unit stays inactive, inspect the descriptors and reinitialize the gate before comparing. Restart from the original host for a clean comparison. Resume an interrupted fine-tune with its actual gate, scheduling and optimizer state. For a fitted gate, deleting it generally changes the predictions; rollback uses the saved original.

Under a limited training budget, use the host's last successful fine-tuning peak rate as one candidate, compare one-tenth of that rate with the same update count, and choose by held-out performance and stable gain magnitudes. If that rate is unknown, bracket a rate in short gate-only pilots on the training split, increasing until the gains change measurably while the loss stays finite, then choose on a separate validation split. Start with the host's known stable warmup and decay, or a constant rate in those short pilots. Extend warmup or lower the peak for severe early saturation. Use the same number of examples, validation frequency, seeds and maximum updates for the unchanged-recipe comparison, then allocate equal search and training budgets to both sides. A fresh head for different classes must first be trained against the new labels. Baseline equality in that case is between matched new heads. It cannot preserve scores for different labels.

Report separately the conversion-time output difference on identical inputs, outcomes under unchanged settings and outcomes after equal-budget retuning. Include an ungated host trained on the same target data with the same opportunities to tune its permitted weights, and compare with a learned image-independent channel scale to test the value of conditioning. One gate adds $2Ed$ weights and about $2Ed$ matrix multiply-adds per image plus the spatial reduction and rescaling. Freezing the host saves its optimizer slots; gradients still pass through the fixed downstream layers to train the gate. A cross-channel global descriptor prevents the one-pass per-slice schedule in this block. Keep the wide feature tensor or recompute it after the descriptor is known. Compare exported latency, peak storage, validation accuracy and errors on changed backgrounds. Reject a gate that breaches the device budget or lacks a useful advantage over the comparable controls. Failure within one tuning budget does not identify its cause.

## Source and review records

Original training runs, per-seed uncertainty, device performance on new targets and the proposed gate's benefit remain unverified.
