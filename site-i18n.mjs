// 英語の文言を既定値とし、他言語では必要な辞書だけを読み込む。
const language = document.documentElement.lang
let messages = {}
if (language && language !== 'en') {
  try {
    messages = (await import(`./locales/${language}/runtime.mjs`)).default
  } catch (error) {
    console.warn('Could not load the interface translations', error)
  }
}

export function translate(source, values) {
  const message = Object.hasOwn(messages, source) ? messages[source] : source
  return values ? message.replace(/\{(\w+)\}/g, (match, name) => Object.hasOwn(values, name) ? values[name] : match) : message
}
