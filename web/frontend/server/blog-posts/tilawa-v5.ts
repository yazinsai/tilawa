import type { LocalArticle } from "./types.js";

const release = {
  coverImage: "/blog/tilawa-v5/cover.png",
  publishedAt: "2026-12-17T08:00:00.000Z",
  updatedAt: "2026-12-17T08:00:00.000Z",
};

export const post: LocalArticle = {
  ...release,
  slug: "tilawa-v5",
  alternateSlug: "tilawa-v5-ar",
  headline: "Tilawa v5: build a Quran app that corrects pronunciation and tajweed offline",
  excerpt: "Tilawa already followed you word by word and caught memorization mistakes. v5 adds the missing piece: it hears a wrong vowel, a dropped shadda or a short ghunna, on the device, while you recite.",
  keyword: "Quran pronunciation and tajweed",
  content: `Say you’re reciting **ٱلْحَمْدُ لِلَّهِ** and you put a fatḥah on the د instead of a ḍammah. You said *al-ḥamda*.

Tilawa v5 can flag it.

As you move on to **ٱلْعَٰلَمِينَ**, it can also check whether you doubled the ب in **رَبِّ**. All of this happens on your phone, with no internet.

That was the missing piece. Tilawa already followed the reciter word by word and caught memorization mistakes (wrong, missed and extra words). With v5 you can build a Quran app that does both of those *and* corrects pronunciation and tajweed... offline, free and open source!

![The highlight moves across Al-Fātiḥah as you recite.](/blog/tilawa-v5/tracking.svg)

[Try it here](https://tilawa.dev/). Turn on **Pronunciation & Tajweed (v5)**. Once the models download, put your phone in airplane mode and recite!

## Why one vowel is hard

A speech model that has heard Al-Fātiḥah thousands of times knows what comes next. Play it *al-ḥamda* and it will often hear what it expects: *al-ḥamdu*.

That’s what you want for following along. Knowing the rest of the ayah is how Tilawa keeps your place when you pause, repeat yourself or recite in a noisy room. It’s also why a wrong vowel can slip past.

So v5 splits the job in two.

The tracker keeps listening to the whole ayah. As you finish each word, a second, much smaller model checks its pronunciation. It gets a short clip around that word (including the words on either side when available).

![A scan isolates one word in a longer waveform.](/blog/tilawa-v5/verifier.svg)

The word check is **2.19 MB** (2.1 million parameters, int8 ONNX). In our test it took **2.06 milliseconds per word** on a single CPU thread, so it keeps up with you easily.

## What it catches

On our phone benchmark, v5 picked up **96.2%** of mismatches involving a vowel inside a word. It distinguished light ر and ل from heavy ones **92.8%** of the time. On studio audio those numbers were **99.1%** and **99.7%**.

Switch between phone and studio below.

:::widget v5-results

We kept the recordings untouched. For vowels and letters, we changed the sound the model was told to expect. Could it tell the difference? For tajweed, we checked whether it could distinguish sounds like a short ghunna from a held one. We set a separate threshold for each test, targeting one false alarm per 100 matching examples.

Phone audio is the harder test, and it’s the one your users will give you.

The weak spots are on the phone, too. Letter swaps (a letter said from the wrong makhraj) came in at **58.8%**, and qalqalah at **61.4%**.

## On real mistakes

How often does that translate into catching an actual mistake?

We tried it on phone recordings people sent us through [tilawa.dev/help](https://tilawa.dev/help/) (a small set we use during development). It caught **9 of 15** real mistakes and didn’t flag any of the 15 correct examples.

It missed 6.

That’s too small a sample to call a final score, and it’s why I wouldn’t treat a screen full of green words as an all-clear. Tilawa is for practising between lessons. Your teacher still has the last word.

## Put it in your app

The code and weights are free under the [MIT license](https://github.com/yazinsai/tilawa/blob/main/LICENSE), including for commercial apps. There’s no API key, no per-minute fee and no server to run.

It runs in the browser, in Node and in React Native, with SDKs for iOS and macOS (Swift), Android and Flutter. Turn on Pronunciation Mode and the word check loads with the tracker:

\`\`\`bash
npm i @tilawa/core onnxruntime-web
\`\`\`

\`\`\`ts
import { createTilawa } from "@tilawa/core/web";

const tilawa = await createTilawa(); // the v3 tracker and the v5 word check, cached after the first download
const session = tilawa.startFreeRecitation({ pronunciation: true });

session.subscribe((e) => {
  if (e.type === "position" && e.observed[0]) highlight(e.observed[0].word);
  // memorization ("wrong_word") and pronunciation ("short_vowel", "missing_shadda", "ghunna"…) in one stream
  if (e.type === "checker" && e.state === "confirmed") mark(e.location, e.errorClass);
});

await tilawa.listen(session);
\`\`\`

In Swift it’s \`pronunciation: .all\`, in Kotlin \`SessionPolicy.Pronunciation.All\` and in Dart \`Pronunciation.all\`.

The native SDKs (Swift, Android, Flutter) and React Native are still marked experimental.

- **Code:** [github.com/yazinsai/tilawa](https://github.com/yazinsai/tilawa)
- **Package:** [@tilawa/core 2.5.0](https://www.npmjs.com/package/@tilawa/core/v/2.5.0)
- **What changed:** the [changelog](https://github.com/yazinsai/tilawa/blob/main/packages/tilawa-core/CHANGELOG.md) and the [model card](https://github.com/yazinsai/tilawa/blob/main/docs/model-card.md)

## What it can’t do yet

- **Letters and qalqalah on phones.** 58.8% and 61.4% are the numbers I most want to raise.
- **Hafs only.** Other qira’at won’t be followed well.
- **No fast hadr or children’s voices** yet.
- **Real-world accuracy is still a small sample.** 9 of 15 is encouraging, not settled.

(For the curious: v5 took 15½ days after [v2](/blog/tilawa-v2) and about **$11,356** of Modal compute, every experiment included. That covers a v4 tracker we trained and then didn’t ship. I handed the work to Gemini 4 Neon in T3 Code again.)

## FAQ

### Does it work offline?

Yes. After the first download, the tracker, the word check and the Quran reference are cached on the device. Following along, memorization checks and pronunciation checks all run locally, and the audio never leaves the device.

### Can I use it in a commercial app?

Yes. The MIT license covers the SDK, both v3 trackers and the v5 pronunciation model. Include the license and keep the applicable third-party notices.

### Which platforms does it support?

Web, Node and React Native through [@tilawa/core](https://www.npmjs.com/package/@tilawa/core/v/2.5.0), plus SDKs for iOS and macOS (Swift), Android and Flutter. The native SDKs and React Native are still experimental.

### How accurate is it?

In the phone comparison above, the verifier detected 96.2% of internal vowel mismatches and 83.8% of final vowel mismatches. Results varied a lot by test. On two separate tests with edited audio, it caught only 5 of 29 final vowel changes marked audible and 0 of 45 short-vowel changes on the pronunciation development set at the 1% false-alarm target.

### How big is the download?

The word check adds 2.19 MB. You also need the tracker (25 MB Lite for phones, 68 MB Full) and the Quran reference.

### How much better is it than v3?

We measured the v5 word check with the v3 tracker running. We don’t have a tracker-only result on the same tests, so we can’t put a number on the gain.

---

Turn on Pronunciation & Tajweed (v5) at [tilawa.dev](https://tilawa.dev) and recite Al-Fātiḥah. Try getting a vowel wrong on purpose!`,
};

export const arabic: LocalArticle = {
  ...release,
  slug: "tilawa-v5-ar",
  lang: "ar",
  alternateSlug: "tilawa-v5",
  headline: "تلاوة v5: فحص النطق والتجويد على جهازك، بدون إنترنت",
  excerpt: "تلاوة كان يتابعك كلمة كلمة وينبّهك على أخطاء الحفظ. الإصدار الخامس يضيف القطعة الناقصة: يسمع الحركة الخطأ والشدّة الساقطة والغنّة الناقصة، على جهازك وأنت تقرأ.",
  keyword: "مراجعة التلاوة والتجويد",
  content: `لو قرأت **ٱلْحَمْدُ لِلَّهِ** وفتحت الدال بدل ما تضمّها...

تلاوة v5 يقدر ينبّهك.

ولين توصل **ٱلْعَٰلَمِينَ** يقدر يراجع إذا شدّدت الباء في **رَبِّ**. وكل هذا على جوالك، بدون إنترنت.

هذي كانت القطعة الناقصة. تلاوة كان يتابع القارئ كلمة كلمة وينبّهه على أخطاء الحفظ (كلمة خطأ أو ناقصة أو زائدة). مع الإصدار الخامس تقدر تبني تطبيق قرآن يسوّي هذا كله *ويصحّح* النطق والتجويد... بدون إنترنت، ومجانًا، ومفتوح المصدر!

![يتحرّك المؤشر مع كلمات الفاتحة.](/blog/tilawa-v5/tracking-ar.svg)

[جرّبه هنا](https://tilawa.dev/). فعّل **Pronunciation & Tajweed (v5)**، وبعد ما تنزل النماذج حط جوالك على وضع الطيران واقرأ!

## ليش الحركة الوحدة صعبة؟

نموذج الكلام اللي سمع الفاتحة آلاف المرات يعرف وش الكلمة الجاية. لو قلت *الحمدَ* بالفتح، كثير يسمع اللي يتوقّعه: *الحمدُ*.

وهذا اللي نبيه عشان يتابعك. معرفة بقية الآية هي اللي تخلّي تلاوة ما يضيّع مكانك إذا وقفت أو كرّرت أو كان حولك إزعاج. بس هي نفسها اللي تخلّي الحركة الخطأ تعدّي.

فقسمنا الشغل على نموذجين.

المتتبّع يسمع الآية كاملة. ومع كل كلمة، نموذج ثاني أصغر بكثير يراجع نطقها من مقطع صوتي قصير يشمل أيضًا الكلمة اللي قبلها واللي بعدها إذا توفّرتا.

![يفحص النموذج الجزء المظلّل من التسجيل وحده.](/blog/tilawa-v5/verifier-ar.svg)

حجم فاحص الكلمة **٢٫١٩ ميغابايت** (٢٫١ مليون مُعامل، ONNX بدقّة int8). وفي اختبارنا أخذ **٢٫٠٦ ملّي ثانية لكل كلمة** على مسار معالجة واحد، يعني يلحقك بسهولة.

## وش يلتقط؟

في اختبار الهاتف، التقط **٩٦٫٢٪** من حالات اختلاف الحركة وسط الكلمة، وميّز الراء واللام المرقّقتين عن المفخّمتين في **٩٢٫٨٪** من الحالات. وفي الاستوديو كانت النسبتان **٩٩٫١٪** و**٩٩٫٧٪**.

بدّل بين الهاتف والاستوديو تحت.

:::widget v5-results-ar

خلّينا التسجيل مثل ما هو وغيّرنا الحركة أو الحرف اللي يتوقّعه الفاحص. هل يلاحظ الفرق؟ وفي التجويد اختبرنا مثلًا هل يميّز الغنّة القصيرة من الغنّة الممتدّة. ضبطنا كل اختبار على أساس إنذار خاطئ واحد تقريبًا لكل مئة حالة مطابقة.

تسجيلات الهاتف هي الاختبار الأصعب، وهي اللي بيعطيك إياها مستخدمينك.

ونقاط الضعف على الهاتف بعد. إبدال حرف بحرف (النطق من غير المخرج) وصل **٥٨٫٨٪**، والقلقلة **٦١٫٤٪**.

## مع أخطاء حقيقية

طيب، كم خطأ فعلي يلقط؟

فجرّبناه كذلك على عيّنة صغيرة من تسجيلات هاتف حقيقية أرسلها لنا الناس من [tilawa.dev/help](https://tilawa.dev/help/) (ونستخدمها كذلك أثناء التطوير). التقط **٩ أخطاء من ١٥** خطأ حقيقي، وما نبّه على أيّ كلمة من **١٥ كلمة سليمة**.

فاته ٦.

العيّنة أصغر من أنها تكون نتيجة نهائية، وعشان كذا ما أعتبر الشاشة الخضراء شهادة إن قراءتك سليمة. تلاوة للمراجعة بين الدروس، والكلمة الأخيرة لمعلّمك.

## أضفه لتطبيقك

الكود وأوزان النماذج مجانية [برخصة MIT](https://github.com/yazinsai/tilawa/blob/main/LICENSE) حتى في التطبيقات التجارية. ما فيه مفتاح API ولا رسوم على الاستخدام ولا خادم تشغّله.

يشتغل في المتصفّح وNode وReact Native، وفيه حزم لـ iOS وmacOS (Swift) وأندرويد وFlutter. فعّل وضع النطق ويتحمّل فاحص الكلمة مع المتتبّع:

\`\`\`bash
npm i @tilawa/core onnxruntime-web
\`\`\`

\`\`\`ts
import { createTilawa } from "@tilawa/core/web";

const tilawa = await createTilawa(); // the v3 tracker and the v5 word check, cached after the first download
const session = tilawa.startFreeRecitation({ pronunciation: true });

session.subscribe((e) => {
  if (e.type === "position" && e.observed[0]) highlight(e.observed[0].word);
  // memorization ("wrong_word") and pronunciation ("short_vowel", "missing_shadda", "ghunna"…) in one stream
  if (e.type === "checker" && e.state === "confirmed") mark(e.location, e.errorClass);
});

await tilawa.listen(session);
\`\`\`

في Swift تكتب \`pronunciation: .all\`، وفي Kotlin \`SessionPolicy.Pronunciation.All\`، وفي Dart \`Pronunciation.all\`.

حزم Swift وأندرويد وFlutter وReact Native لسّا تجريبية.

- **الكود:** [github.com/yazinsai/tilawa](https://github.com/yazinsai/tilawa)
- **الحزمة:** [@tilawa/core 2.5.0](https://www.npmjs.com/package/@tilawa/core/v/2.5.0)
- **التفاصيل:** [سجلّ التغييرات](https://github.com/yazinsai/tilawa/blob/main/packages/tilawa-core/CHANGELOG.md) و[بطاقة النموذج](https://github.com/yazinsai/tilawa/blob/main/docs/model-card.md)

## وش ما يقدر عليه للحين؟

- **الحروف والقلقلة على الهاتف.** ٥٨٫٨٪ و٦١٫٤٪ أكثر رقمين أبي أرفعهم.
- **رواية حفص فقط.** القراءات الثانية ما يتابعها زين.
- **لا الحدر السريع ولا أصوات الأطفال** للحين.
- **الدقّة مع الأخطاء الحقيقية مبنية على عيّنة صغيرة.** ٩ من ١٥ بداية مشجّعة، مو حكم نهائي.

(للفضوليين: الإصدار الخامس أخذ ١٥ يوم ونص بعد [الإصدار الثاني](/blog/tilawa-v2)، ونحو **١١٬٣٥٦ دولارًا** من حوسبة Modal، بكل التجارب. ومن ضمنها متتبّع للإصدار الرابع درّبناه وما نشرناه. وسلّمت الشغل مرّة ثانية لـ Gemini 4 Neon في T3 Code.)

## أسئلة شائعة

### هل يحتاج إنترنت؟

لا. بعد أول تنزيل، يُحفظ المتتبّع وفاحص الكلمة ونص القرآن المرجعي على الجهاز. المتابعة وفحص الحفظ وفحص النطق كلها تشتغل محليًا، وصوتك ما يطلع من جهازك.

### أقدر أستخدمه في تطبيق تجاري؟

إي، رخصة MIT تشمل الكود وأوزان المتتبّع بنسختيه وفاحص النطق الجديد. أرفق الرخصة واحتفظ بإشعارات حقوق الأطراف الأخرى.

### على أيّ منصّات يشتغل؟

الويب وNode وReact Native عن طريق [@tilawa/core](https://www.npmjs.com/package/@tilawa/core/v/2.5.0)، وحزم لـ iOS وmacOS (Swift) وأندرويد وFlutter. حزم الأجهزة وReact Native لسّا تجريبية.

### كم دقّته؟

في مقارنة الهاتف أعلاه، التقط ٩٦٫٢٪ من حالات اختلاف الحركة وسط الكلمة و٨٣٫٨٪ في آخرها. وفي اختبارين منفصلين على صوت معدّل كانت النتيجة أضعف بكثير. رصد ٥ من ٢٩ تغييرًا صُنّف مسموعًا في آخر الكلمة، ولم يرصد أيًّا من ٤٥ تغييرًا للحركات في مجموعة تطوير النطق، عند استهداف ١٪ من الإنذارات الخاطئة.

### كم حجم التنزيل؟

فاحص الكلمة يضيف ٢٫١٩ ميغابايت. وتحتاج معه المتتبّع (٢٥ ميغابايت للنسخة الخفيفة Lite للجوالات، أو ٦٨ ميغابايت للكاملة Full) ونص القرآن المرجعي.

### كم تحسّن عن الإصدار الثالث؟

قسنا فاحص الكلمة ومتتبّع الإصدار الثالث شغّال معه. ما عندنا نتيجة للمتتبّع وحده على نفس الاختبارات، فما نقدر نعطي رقم للتحسّن.

---

فعّل Pronunciation & Tajweed (v5) في [tilawa.dev](https://tilawa.dev) واقرأ الفاتحة. وجرّب تغلط في حركة متعمّد!`,
};
