#pragma once

#include "common.cu"

std::map<int, int> key_states;
float mouse_scroll_y = 10.0f;
int visible_flags = View::VisibleFlag::frustum | View::VisibleFlag::tile_frustum;

static GLuint loadShaderFromSourceCode(GLenum type, const char* sourcecode, int length)
{
    GLuint shaderId = glCreateShader(type);

    glShaderSource(shaderId, 1, &sourcecode, &length);
    glCompileShader(shaderId);

    GLint isCompiled = 0;
    glGetShaderiv(shaderId, GL_COMPILE_STATUS, &isCompiled);
    if(isCompiled == GL_FALSE)
    {
        GLint maxLength = 0;
        glGetShaderiv(shaderId, GL_INFO_LOG_LENGTH, &maxLength);

        auto errorLog = std::make_unique<GLchar[]>(maxLength);
        glGetShaderInfoLog(shaderId, maxLength, &maxLength, &errorLog[0]);

        std::cout << "Error compiling " << std::endl
            << &errorLog[0] << std::endl;
        glDeleteShader(shaderId); // Don't leak the shader.
        return 0;
    }

    return shaderId;
}

static GLuint loadShaderFromFile(GLenum type, const char* filepath)
{
    std::cout << "Loading shader '" << filepath << "'" << std::endl;

    std::ifstream fstream;
    fstream.open(filepath);

    if (!fstream.is_open())
    {
        std::cout << "Unable to open file '" << filepath << "'" << std::endl;
        return 0;
    }

    std::stringstream sstream;
    std::string line;
    while (std::getline(fstream, line))
        sstream << line << '\n';
    line = sstream.str();

    GLuint shaderId = loadShaderFromSourceCode(type, line.c_str(), line.length());
    if (!shaderId)
        std::cout << "...with filepath '" << filepath << "'"; 

    return shaderId;
}

struct shader_load_data_t {
    GLenum type;
    const char* filepath;
};

static GLuint createProgram(std::vector<shader_load_data_t> shader_load_data)
{
    GLuint program;
    program = glCreateProgram();

    std::vector<GLuint> shaders;
    shaders.reserve(shader_load_data.size());
    for (auto& s : shader_load_data) {
        GLuint shader = loadShaderFromFile(s.type, s.filepath);
        shaders.push_back(shader);
        glAttachShader(program, shader);
    }

    glLinkProgram(program);

    for (auto& s : shaders)
        glDeleteShader(s);

    return program;
}

void display(uvec2 res, std::function<glm::vec4*(uvec3, View)> update) {
    assert(glfwInit() == GLFW_TRUE);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 0);
    glfwWindowHint(GLFW_RESIZABLE, GLFW_FALSE);
    glfwWindowHint(GLFW_SCALE_TO_MONITOR, GLFW_FALSE);
    glfwWindowHint(GLFW_SCALE_FRAMEBUFFER, GLFW_FALSE);
    auto window = glfwCreateWindow(res.x, res.y, "Clustered Shading Debug", nullptr, nullptr);
    glfwSetInputMode(window, GLFW_STICKY_KEYS, GLFW_TRUE);
    glfwMakeContextCurrent(window);
    assert(glewInit() == GLEW_OK);

    glfwSwapInterval(1);
    glClearColor(.2, .1, 0, 1);
    // lock the window to a fixed square size (tiling window managers honor min == max)
    glfwSetWindowSizeLimits(window, res.x, res.y, res.x, res.y);
    glfwSetWindowAspectRatio(window, 1, 1);
    // keep the image square even if the compositor resizes the window anyway:
    // letterbox the viewport into the framebuffer
    auto set_viewport = [] (GLFWwindow *w) {
        int fw, fh;
        glfwGetFramebufferSize(w, &fw, &fh);
        int s = std::min(fw, fh);
        glViewport((fw - s) / 2, (fh - s) / 2, s, s);
    };
    set_viewport(window);
    glfwSetFramebufferSizeCallback(window, [] (GLFWwindow *w, int, int) {
        int fw, fh;
        glfwGetFramebufferSize(w, &fw, &fh);
        int s = std::min(fw, fh);
        glViewport((fw - s) / 2, (fh - s) / 2, s, s);
    });

    // std::this_thread::sleep_for(1s);
    auto display_program = createProgram({
        {GL_VERTEX_SHADER, "vertex.glsl"},
        {GL_FRAGMENT_SHADER, "fragment.glsl"}
    });
    glUseProgram(display_program);

    GLuint tex;
    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);

    enum { vertex_position, vertex_uv };
    GLuint vao;
    GLuint vbos[2];
    glCreateVertexArrays(1, &vao);
    glGenBuffers(2, vbos);
    glBindVertexArray(vao);
    glEnableVertexAttribArray(vertex_position);
    glBindBuffer(GL_ARRAY_BUFFER, vbos[vertex_position]);
    glm::vec2 vertex_positions[] = { {-1, -1}, {1, -1}, {1, 1}, {-1, -1}, {1, 1}, {-1, 1} };
    glBufferData(GL_ARRAY_BUFFER, sizeof (vertex_positions), vertex_positions, GL_STATIC_DRAW);
    glVertexAttribPointer(vertex_position, 2, GL_FLOAT, GL_FALSE, 0, nullptr);
    glEnableVertexAttribArray(vertex_uv);
    glBindBuffer(GL_ARRAY_BUFFER, vbos[vertex_uv]);
    glm::vec2 vertex_uvs[] = { {0, 0}, {1, 0}, {1, 1}, {0, 0}, {1, 1}, {0, 1} };
    glBufferData(GL_ARRAY_BUFFER, sizeof (vertex_uvs), vertex_uvs, GL_STATIC_DRAW);
    glVertexAttribPointer(vertex_uv, 2, GL_FLOAT, GL_FALSE, 0, nullptr);

    glfwSetKeyCallback(window, [] (GLFWwindow *window, int key, int scancode, int action, int mods) {
        if (!mods && key == GLFW_KEY_ESCAPE) glfwSetWindowShouldClose(window, true);
        int value = action == GLFW_PRESS ? 1 : (action == GLFW_RELEASE ? -1 : 0);
        if (value != 0)
            key_states.insert_or_assign(key, value);
    });
    auto update_key_states = [] {
        for (auto& [_, v] : key_states) {
            v += sign(v);
        }
    };

    glfwSetScrollCallback(window, [] (GLFWwindow* window, double dx, double dy) {
        mouse_scroll_y = max(3.0f, mouse_scroll_y - dy);
    });

    uvec3 tile_coord = uvec3(grid_size - 1);
    vec2 look_at = vec2(0, 0);
    int lights_offset = 0;

    while (!glfwWindowShouldClose(window)) {
        // handle input
        update_key_states();
        glfwPollEvents();
        dvec2 mouse;
        glfwGetCursorPos(window, &mouse.x, &mouse.y);
        int ww, wh;
        glfwGetWindowSize(window, &ww, &wh);
        tile_coord.x += (key_states[GLFW_KEY_D] % 8 == 1) - (key_states[GLFW_KEY_A] % 8 == 1);
        tile_coord.y += (key_states[GLFW_KEY_W] % 8 == 1) - (key_states[GLFW_KEY_S] % 8 == 1);
        tile_coord.z += (key_states[GLFW_KEY_Q] % 8 == 1) - (key_states[GLFW_KEY_E] % 8 == 1);
        tile_coord = tile_coord % uvec3(grid_size);
        if (key_states[GLFW_KEY_SPACE] == 1) {
            look_at = vec2(0, 0);
            mouse_scroll_y = 10.0f;
        }
        look_at.x += (key_states[GLFW_KEY_RIGHT] > 0) - (key_states[GLFW_KEY_LEFT] > 0);
        look_at.y += (key_states[GLFW_KEY_DOWN] > 0) - (key_states[GLFW_KEY_UP] > 0);
        lights_offset += (key_states[GLFW_KEY_M] % 8 == 1) - (key_states[GLFW_KEY_N] % 8 == 1);
        if ((key_states[GLFW_KEY_1] % 8 == 1))
            visible_flags ^= View::VisibleFlag::frustum;
        if ((key_states[GLFW_KEY_2] % 8 == 1))
            visible_flags ^= View::VisibleFlag::tile_frustum;
        if ((key_states[GLFW_KEY_3] % 8 == 1))
            visible_flags ^= View::VisibleFlag::tile_lights;
        if ((key_states[GLFW_KEY_4] % 8 == 1))
            visible_flags ^= View::VisibleFlag::lights;
        View view {
            .origin = (vec2(mouse.x, mouse.y) / vec2(ww, wh) * 2.0f - 1.0f) * vec2(-1, 1) * pi<float>(),
            .look_at = look_at,
            .zoom = mouse_scroll_y,
            .lights_offset = lights_offset,
            .visible_flags = visible_flags,
        };
        view.origin.y = max(min(view.origin.y, pi<float>() * 0.45f), -pi<float>() * 0.45f);

        // draw the image using ray marching
        vec4 *image = update(tile_coord, view);
        glBindTexture(GL_TEXTURE_2D, tex);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA32F, res.x, res.y, 0, GL_RGBA, GL_FLOAT, image);

        // present the image to screen
        glUseProgram(display_program);
        glClear(GL_COLOR_BUFFER_BIT);
        glBindTexture(GL_TEXTURE_2D, tex);
        glDrawArrays(GL_TRIANGLES, 0, 6);
        glfwSwapBuffers(window);
    }

    glfwTerminate();
}
