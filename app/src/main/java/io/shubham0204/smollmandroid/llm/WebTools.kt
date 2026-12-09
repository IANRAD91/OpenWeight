/*
 * OpenWeight: web search and page reading for local models.
 *
 * The model asks for a tool by replying with one line:
 *   TOOL {"name": "search", "query": "..."}
 *   TOOL {"name": "open", "url": "https://..."}
 * The app runs it, feeds the result back as the next message, and the model either asks
 * for another tool or answers. This text protocol works with any GGUF model, no native
 * function-calling support needed.
 */

package io.shubham0204.smollmandroid.llm

import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.jsonPrimitive
import okhttp3.FormBody
import okhttp3.OkHttpClient
import okhttp3.Request
import org.jsoup.Jsoup
import java.net.URLDecoder
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.TimeUnit

object WebTools {
    /** Most tool uses per question before the model is told to answer. */
    const val MAX_STEPS = 5
    private const val PAGE_CHARS = 2500
    private const val SEARCH_RESULTS = 5

    private const val UA =
        "Mozilla/5.0 (Linux; Android 15) AppleWebKit/537.36 (KHTML, like Gecko) " +
            "Chrome/131.0 Mobile Safari/537.36"

    private val http =
        OkHttpClient.Builder()
            .connectTimeout(15, TimeUnit.SECONDS)
            .readTimeout(20, TimeUnit.SECONDS)
            .followRedirects(true)
            .build()

    private val json = Json { ignoreUnknownKeys = true; isLenient = true }

    data class ToolCall(val name: String, val arg: String) {
        fun describe(): String =
            when (name) {
                "search" -> "Searching: $arg"
                "open" -> "Reading: $arg"
                else -> "Tool: $name"
            }
    }

    fun systemPrompt(): String {
        val today = SimpleDateFormat("yyyy-MM-dd", Locale.US).format(Date())
        return """
            You are a helpful assistant running locally on the user's phone. You can look things up on the internet.

            To use a tool, reply with ONLY one line in exactly this form and nothing else:
            TOOL {"name": "search", "query": "your search terms"}
            TOOL {"name": "open", "url": "https://example.com/page"}

            - search: web search. Returns titles, links and short snippets.
            - open: reads the text of one web page. Use it when the snippets aren't enough.

            Rules:
            - Use tools for anything current, specific, numeric, or that you're unsure of. Don't guess facts.
            - One tool call per reply. After a TOOL RESULT, either call another tool or answer.
            - When you answer, be direct, then list the URLs you used under "Sources:".
            - If the question doesn't need the internet, just answer.
            Today's date is $today.
            """.trimIndent()
    }

    private val thinkBlock = Regex("<think>.*?</think>", RegexOption.DOT_MATCHES_ALL)
    private val openThink = Regex("<think>.*$", RegexOption.DOT_MATCHES_ALL)
    private val toolLine = Regex("""TOOL\s*(\{.*\})""", RegexOption.DOT_MATCHES_ALL)

    /** The reply with any reasoning blocks (finished or still streaming) removed. */
    private fun visiblePart(text: String): String = openThink.replace(thinkBlock.replace(text, ""), "")

    /** True while a streaming reply is (so far) a tool call, so the UI can hide it. */
    fun looksLikeToolCall(partial: String): Boolean {
        val v = visiblePart(partial).trimStart()
        return v.isNotEmpty() && "TOOL".startsWith(v.take(4)) && (v.length < 4 || v.startsWith("TOOL"))
    }

    fun parseToolCall(reply: String): ToolCall? {
        val v = visiblePart(reply).trim()
        if (!v.startsWith("TOOL")) return null
        val raw = toolLine.find(v)?.groupValues?.get(1) ?: return null
        val obj = parseFirstJsonObject(raw) ?: return null
        val name = obj["name"]?.jsonPrimitive?.content?.lowercase() ?: return null
        return when (name) {
            "search" -> obj["query"]?.jsonPrimitive?.content?.let { ToolCall("search", it) }
            "open" -> obj["url"]?.jsonPrimitive?.content?.let { ToolCall("open", it) }
            else -> ToolCall(name, "")
        }
    }

    /** Parse the first {...} object, ignoring anything the model wrote after it. */
    private fun parseFirstJsonObject(text: String): JsonObject? {
        var depth = 0
        var inString = false
        var escaped = false
        for ((i, c) in text.withIndex()) {
            if (inString) {
                when {
                    escaped -> escaped = false
                    c == '\\' -> escaped = true
                    c == '"' -> inString = false
                }
                continue
            }
            when (c) {
                '"' -> inString = true
                '{' -> depth++
                '}' -> {
                    depth--
                    if (depth == 0) {
                        return runCatching { json.parseToJsonElement(text.substring(0, i + 1)) as JsonObject }
                            .getOrNull()
                    }
                }
            }
        }
        return null
    }

    /** Run a tool. Never throws: errors come back as text the model can read. */
    fun run(call: ToolCall): String =
        try {
            when (call.name) {
                "search" -> search(call.arg)
                "open" -> open(call.arg)
                else -> "Unknown tool '${call.name}'. Use search or open."
            }
        } catch (e: Exception) {
            "Tool error: ${e.message ?: e.javaClass.simpleName}"
        }

    private fun search(query: String): String {
        val results = searchDuckDuckGoHtml(query).ifEmpty { searchDuckDuckGoLite(query) }
        if (results.isEmpty()) return "No results."
        return results.joinToString("\n") { (title, url, snippet) -> "- $title\n  $url\n  $snippet" }
    }

    private fun post(url: String, query: String): String {
        val req =
            Request.Builder()
                .url(url)
                .header("User-Agent", UA)
                .post(FormBody.Builder().add("q", query).build())
                .build()
        http.newCall(req).execute().use { return it.body?.string().orEmpty() }
    }

    private fun unwrap(href: String): String {
        val raw = if (href.startsWith("//")) "https:$href" else href
        val marker = "uddg="
        val i = raw.indexOf(marker)
        if (i < 0) return raw
        val end = raw.indexOf('&', i).let { if (it < 0) raw.length else it }
        return URLDecoder.decode(raw.substring(i + marker.length, end), "UTF-8")
    }

    private fun searchDuckDuckGoHtml(query: String): List<Triple<String, String, String>> {
        val doc = Jsoup.parse(post("https://html.duckduckgo.com/html/", query))
        return doc.select(".result")
            .filterNot { it.hasClass("result--ad") }
            .mapNotNull { res ->
                val a = res.selectFirst("a.result__a") ?: return@mapNotNull null
                Triple(a.text(), unwrap(a.attr("href")), res.selectFirst(".result__snippet")?.text().orEmpty())
            }
            .take(SEARCH_RESULTS)
    }

    private fun searchDuckDuckGoLite(query: String): List<Triple<String, String, String>> {
        val doc = Jsoup.parse(post("https://lite.duckduckgo.com/lite/", query))
        val links = doc.select("a.result-link")
        val snippets = doc.select("td.result-snippet")
        return links.mapIndexed { i, a ->
            Triple(a.text(), unwrap(a.attr("href")), snippets.getOrNull(i)?.text().orEmpty())
        }.take(SEARCH_RESULTS)
    }

    private fun open(url: String): String {
        if (!url.startsWith("http://") && !url.startsWith("https://")) return "Not a web address: $url"
        val req = Request.Builder().url(url).header("User-Agent", UA).build()
        val html = http.newCall(req).execute().use { resp ->
            if (!resp.isSuccessful) return "Page returned HTTP ${resp.code}."
            resp.body?.string().orEmpty()
        }
        val doc = Jsoup.parse(html, url)
        doc.select("script, style, nav, header, footer, aside, form, noscript, svg, iframe").remove()
        val text = (doc.selectFirst("article, main") ?: doc.body() ?: doc).text().trim()
        if (text.isEmpty()) return "Page had no readable text."
        return if (text.length > PAGE_CHARS) text.take(PAGE_CHARS) + " ...(truncated)" else text
    }
}
